"""Image-only current/archived method comparison on retained legacy min5 dev features."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import batch_stata, blend_anchors, factorial_summary, prompt_means
from fakeddit_v3.zeroshot import load_prototypes


def load_old_dev(cfg):
    root = Path(cfg["historical_binary"])
    meta = read_json(root / "run.json")
    if (
        cfg["test_enabled"] is not False
        or meta["split"] != "dev"
        or meta["mode"] != "full"
        or meta["samples"] != cfg["expected_samples"]
        or meta["cohort"]["cohort_sha256"] != cfg["expected_cohort_sha256"]
        or read_json(root / "completed.json")["run_sha256"] != file_hash(root / "run.json")
        or file_hash(root / "replay_scores.npz") != meta["output_sha256"]["replay_scores.npz"]
    ):
        raise ValueError("Historical image dev identity/checksum mismatch")
    verify_files(cfg["legacy_truth"])
    prior = Path(cfg["legacy_truth"])
    old_plan = read_json(prior / "plan.json")
    if old_plan["cohort"] != meta["cohort"]:
        raise ValueError("Legacy labels/cohort mismatch")
    with np.load(root / "replay_scores.npz", allow_pickle=False) as data:
        # No title/train array is accessed, including under synthetic regression tests.
        v, ids = data["global_features"].copy(), data["ids"].astype(str).tolist()
        binary = data["labels"].copy()
        anchors = data["image_prototypes"][[1, 0]].copy()
        if data["class_names"].astype(str).tolist() != ["fake", "real"]:
            raise ValueError("Historical binary class order changed")
        saved = {"clip": data["p_clip_image"][:, [1, 0]].copy()}
        groups = {}
        for seed in cfg["grouping_seeds"]:
            saved[f"stata_{seed}"] = data[f"p_stata_image_s{seed}"][:, [1, 0]].copy()
            groups[str(seed)] = data[f"groups_s{seed}"].copy()
    labels = np.asarray(read_json(prior / "labels.json"))
    if (
        ids != read_json(prior / "ids.json")
        or len(ids) != len(set(ids))
        or len(ids) != cfg["expected_samples"]
        or labels.shape != (len(ids),)
        or not np.isin(labels, range(6)).all()
        or not np.array_equal((labels > 0).astype(int), (binary == 0).astype(int))
    ):
        raise ValueError("Historical ID/order/label mapping mismatch")
    features = Path(cfg["legacy_features"])
    feature_meta = read_json(features / "run.json")
    checksum = file_hash(features / "features.npz")
    if (
        checksum != feature_meta["output_sha256"]["features.npz"]
        or checksum != old_plan["source_features_sha256"]
    ):
        raise ValueError("Cross-run image-feature checksum mismatch")
    with np.load(features / "features.npz", allow_pickle=False) as data:
        if data["dev_ids"].astype(str).tolist() != ids:
            raise ValueError("Image-feature ID order mismatch")
        np.testing.assert_array_equal(v, data["dev_image"])
    return dict(
        v=unit(v),
        ids=ids,
        labels=labels,
        old_binary=unit(anchors),
        saved=saved,
        groups=groups,
        cohort=meta["cohort"],
        runtime=meta["model_runtime"],
        feature_sha256=checksum,
        historical_replay_sha256=file_hash(root / "replay_scores.npz"),
    )


def load_banks(cfg, block):
    study, legacy, prompt = [Path(cfg[k]) for k in ["current_study", "legacy_prototypes", "prompt_source"]]
    for path in [legacy, prompt, Path(cfg["legacy_predictions"])]:
        verify_files(path)
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    encoder = p["metadata"]["identity"]["encoder"]
    for key in ["architecture", "tokenizer", "context_length", "dtype"]:
        if block["runtime"][key] != encoder[key]:
            raise ValueError("Declared legacy/current encoder mismatch: " + key)
    if block["runtime"]["pretrained"] != "metaclip2_worldwide" or block["runtime"]["image_size"] != [
        224,
        224,
    ]:
        raise ValueError("Unexpected archived image backbone")
    native6 = unit(p["image"].mean(1))
    old = read_json(prompt / "plan.json")
    with np.load(prompt / "text_features.npz", allow_pickle=False) as data:
        vectors = data["vectors"].copy()
    if vectors.shape != (len(old["texts"]), block["v"].shape[1]) or not np.isfinite(vectors).all():
        raise ValueError("Prompt vector shape mismatch")
    lookup = {t: i for i, t in enumerate(old["texts"])}
    with np.load(legacy / "prototypes.npz", allow_pickle=False) as data:
        old6 = data["six_image"].copy()
    banks = {}
    for task in cfg["tasks"]:
        current = native6 if task == "6way" else group_anchors(native6)
        historical = old6 if task == "6way" else block["old_binary"]
        entries = [
            dict(family="historical_profile", prompt_seed=None, raw=historical, anchor=unit(historical)),
            dict(family="native", prompt_seed=None, raw=current, anchor=current),
        ]
        trials = [r for r in old["trials"] if r["task"] == task]
        if sorted(t["seed"] for t in trials if t["method"] == "waffle") != cfg["prompt_seeds"]:
            raise ValueError("All prompt seeds required")
        means = {(r["method"], r["seed"]): prompt_means(vectors, lookup, r) for r in trials}
        for (family, seed), mean in means.items():
            variants = [(family, mean)]
            if family == "waffle":
                variants.append(
                    ("waffle_semantic", blend_anchors(mean, means[("dclip", None)], cfg["semantic_weight"]))
                )
            for name, raw in variants:
                entries.append(dict(family=name, prompt_seed=seed, raw=raw, anchor=unit(raw)))
                augmented = blend_anchors(current, raw, cfg["legacy_weight"])
                entries.append(
                    dict(family="native_plus_" + name, prompt_seed=seed, raw=augmented, anchor=augmented)
                )
        banks[task] = entries
    return banks


def execute(config_path, output):
    cfg = read_json(config_path)
    block = load_old_dev(cfg)
    banks = load_banks(cfg, block)
    reference = []
    with (Path(cfg["legacy_predictions"]) / "predictions.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["task"] == "6way" and row["method"] == "baseline_image":
                reference.append(row)
    if [r["id"] for r in reference] != block["ids"]:
        raise ValueError("Six-way historical prediction ID/order mismatch")
    np.testing.assert_array_equal([int(r["truth"]) for r in reference], block["labels"])
    records, scores, prototypes, grouping, parity = [], {}, {}, {}, {}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                cohort=block["cohort"],
                feature_sha256=block["feature_sha256"],
                historical_replay_sha256=block["historical_replay_sha256"],
                legacy_runtime=block["runtime"],
                encoder_byte_identity_verified=False,
                title_arrays_loaded=False,
                train_arrays_loaded=False,
                test_opened=False,
                backbone_loaded=False,
                images_encoded=0,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/legacy_fusion.py")]
                },
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=block["ids"],
                labels_6way=block["labels"].tolist(),
                labels_2way=(block["labels"] > 0).astype(int).tolist(),
            ),
        )

        def record(task, bank, method, z, group=None):
            key = f"{task}_{bank['family']}_p{bank['prompt_seed']}_{method}_g{group}"
            scores[key] = z
            y = block["labels"] if task == "6way" else (block["labels"] > 0).astype(int)
            records.append(
                dict(
                    key=key,
                    task=task,
                    phase="zero",
                    family=bank["family"],
                    prompt_seed=bank["prompt_seed"],
                    seed=None,
                    grouping_seed=group,
                    modality="image_only",
                    method=method,
                    metrics=(metrics if task == "6way" else binary_metrics)(y, z.argmax(1)),
                )
            )

        for task, entries in banks.items():
            for bank in entries:
                name = f"{task}_{bank['family']}_p{bank['prompt_seed']}"
                prototypes[name] = bank["anchor"]
                raw = softmax(100 * block["v"] @ bank["raw"].T, axis=1)
                base = softmax(100 * block["v"] @ bank["anchor"].T, axis=1)
                record(task, bank, "unit_image", base)
                if not np.allclose(np.linalg.norm(bank["raw"], axis=1), 1, atol=1e-5):
                    record(task, bank, "raw_mean_image", raw)
                if bank["family"] == "historical_profile":
                    if task == "6way":
                        np.testing.assert_array_equal(raw.argmax(1), [int(r["predicted"]) for r in reference])
                        parity["historical_six_raw_predictions_identical"] = True
                    else:
                        np.testing.assert_array_equal(base.argmax(1), block["saved"]["clip"].argmax(1))
                        parity["binary_clip_max_error"] = float(np.abs(base - block["saved"]["clip"]).max())
                for g in cfg["grouping_seeds"]:
                    result = batch_stata(block["v"], bank["anchor"], g, **cfg["stata"])
                    record(task, bank, "image_stata", result["posterior"], g)
                    if bank["family"] == "historical_profile" and task == "2way":
                        np.testing.assert_array_equal(result["groups"], block["groups"][str(g)])
                        expected = block["saved"][f"stata_{g}"]
                        np.testing.assert_allclose(
                            result["posterior"],
                            expected,
                            atol=cfg.get("historical_posterior_atol", 1e-5),
                            rtol=0,
                        )
                        np.testing.assert_array_equal(result["posterior"].argmax(1), expected.argmax(1))
                        parity[f"binary_stata_g{g}_max_error"] = float(
                            np.abs(result["posterior"] - expected).max()
                        )
                    grouping[f"g{g}"] = result["groups"]
                print("Completed image-only", name, flush=True)
        write_json(out / "runs.json", records)
        summaries = factorial_summary(records)
        write_json(out / "summary.json", summaries)
        current = []
        if cfg.get("current_comparison"):
            verify_files(cfg["current_comparison"])
            current = read_json(Path(cfg["current_comparison"]) / "summary.json")
        method_map = {
            "unit_image": "legacy_unit_image_reference",
            "raw_mean_image": "legacy_image_reference",
            "image_stata": "legacy_image_stata_reference",
        }
        with (out / "comparison.csv").open("w", newline="") as stream:
            fields = [
                "task",
                "family",
                "method",
                "old_dev_n",
                "old_dev_macro_f1",
                "old_dev_accuracy",
                "prompt_std",
                "group_std",
                "new_dev_n",
                "new_dev_macro_f1",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in summaries:
                counterpart = next(
                    (
                        c
                        for c in current
                        if c["task"] == row["task"]
                        and c["family"] == row["family"]
                        and c["modality"] == "image_only"
                        and c["method"] == method_map[row["method"]]
                    ),
                    None,
                )
                writer.writerow(
                    dict(
                        task=row["task"],
                        family=row["family"],
                        method=row["method"],
                        old_dev_n=len(block["ids"]),
                        old_dev_macro_f1=row["macro_f1_mean"],
                        old_dev_accuracy=row["accuracy_mean"],
                        prompt_std=row["prompt_seed_std"],
                        group_std=row["grouping_seed_std"],
                        new_dev_n=1497 if counterpart else None,
                        new_dev_macro_f1=counterpart["macro_f1_mean"] if counterpart else None,
                    )
                )
        write_json(out / "historical_parity.json", parity)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "anchors.npz", **prototypes)
        np.savez_compressed(out / "groups.npz", **grouping)
        with np.load(out / "scores.npz", allow_pickle=False) as replay:
            for r in records:
                metric = metrics if r["task"] == "6way" else binary_metrics
                y = block["labels"] if r["task"] == "6way" else (block["labels"] > 0).astype(int)
                if metric(y, replay[r["key"]].argmax(1)) != r["metrics"]:
                    raise ValueError("Old-dev image metric replay mismatch")
        write_json(
            out / "status.json",
            dict(
                status="complete",
                metrics_replayed=len(records),
                samples=len(block["ids"]),
                historical_parity=parity,
                train_accessed=False,
                test_opened=False,
            ),
        )
        seal_files(out)


def review(source, output):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    cfg = plan["config"]
    block = load_old_dev(cfg)
    if block["feature_sha256"] != plan["feature_sha256"]:
        raise ValueError("Old image source changed")
    banks = load_banks(cfg, block)
    bank_index = {(task, b["family"], b["prompt_seed"]): b for task, rows in banks.items() for b in rows}
    rows = read_json(source / "runs.json")
    with np.load(source / "scores.npz", allow_pickle=False) as saved:
        for row in rows:
            bank = bank_index[(row["task"], row["family"], row["prompt_seed"])]
            if row["method"] == "image_stata":
                z = batch_stata(block["v"], bank["anchor"], row["grouping_seed"], **cfg["stata"])["posterior"]
            else:
                proto = bank["raw"] if row["method"] == "raw_mean_image" else bank["anchor"]
                z = softmax(100 * block["v"] @ proto.T, axis=1)
            np.testing.assert_array_equal(z, saved[row["key"]])
            y = block["labels"] if row["task"] == "6way" else (block["labels"] > 0).astype(int)
            if (metrics if row["task"] == "6way" else binary_metrics)(y, z.argmax(1)) != row["metrics"]:
                raise ValueError("Image review metric mismatch")
    if factorial_summary(rows) != read_json(source / "summary.json"):
        raise ValueError("Image review summary mismatch")
    crossed, crossed_scores = [], {}
    # Small crossed check: original/new prototypes on current dev images too.
    # Read only the v NPZ member; no title or train feature arrays are loaded.
    current_parent = Path(cfg["current_comparison"])
    verify_files(current_parent)
    current_plan = read_json(current_parent / "plan.json")
    truth = read_json(current_parent / "truth.json")
    cache = Path(cfg["current_study"]) / "dev_cache"
    verify_files(cache)
    meta = read_json(cache / "metadata.json")
    if meta["fingerprint"] != current_plan["dev_fingerprint"]:
        raise ValueError("Current-dev image fingerprint mismatch")
    index = {key: i for i, key in enumerate(meta["ids"])}
    if truth["ids"] != current_plan["dev_ids"]:
        raise ValueError("Current-dev truth order mismatch")
    with np.load(cache / "features.npz", allow_pickle=False) as data:
        v = data["v"][[index[k] for k in truth["ids"]]]
    for task in cfg["tasks"]:
        y = np.asarray(truth["labels_" + task])
        for family in ["historical_profile", "native"]:
            bank = bank_index[(task, family, None)]
            values = [("unit_image", None, softmax(100 * v @ bank["anchor"].T, axis=1))]
            for g in cfg["grouping_seeds"]:
                values.append(
                    ("image_stata", g, batch_stata(v, bank["anchor"], g, **cfg["stata"])["posterior"])
                )
            for method, g, z in values:
                key = f"current_{task}_{family}_{method}_g{g}"
                crossed_scores[key] = z
                crossed.append(
                    dict(
                        key=key,
                        task=task,
                        phase="zero",
                        family=family,
                        method=method,
                        seed=None,
                        prompt_seed=None,
                        grouping_seed=g,
                        modality="image_only",
                        metrics=(metrics if task == "6way" else binary_metrics)(y, z.argmax(1)),
                    )
                )
    legacy_proto = Path(cfg["legacy_prototypes"])
    with np.load(legacy_proto / "prototypes.npz", allow_pickle=False) as data:
        reencoded = unit(data["binary_semantic"][[1, 0]])
    prototype_error = float(np.abs(reencoded - block["old_binary"]).max())
    with exclusive_output(output) as out:
        write_json(
            out / "audit.json",
            dict(
                source=str(source),
                metrics_replayed=len(rows),
                scores_replayed=len(rows),
                source_checksums_sha256=file_hash(source / "checksums.json"),
                same_archived_image_features=True,
                old_prompt_reencoded_current_max_error=prototype_error,
                historical_parity=read_json(source / "historical_parity.json"),
                current_cohort_crossed_check=factorial_summary(crossed),
                current_image_cache_fingerprint=meta["fingerprint"],
                current_dev_ids=truth["ids"],
                encoder_byte_identity_verified=False,
                train_arrays_loaded=False,
                title_arrays_loaded=False,
                test_opened=False,
                calibration_fitted=False,
                independent_validation=False,
                warning="Cohort comparisons change class prevalence and sample composition; not a causal min-word filter experiment.",
            ),
        )
        write_json(out / "crossed_current_runs.json", crossed)
        np.savez_compressed(out / "crossed_current_scores.npz", **crossed_scores)
        seal_files(out)
    print("Replayed", len(rows), "old-dev image scores; crossed current-dev", len(crossed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/old_dev_image_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--review-source")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=4):
        if args.review_source:
            review(args.review_source, args.output)
        else:
            execute(args.config, args.output)
