"""Dev-only matched-budget auxiliary training and zero-shot descriptor interaction trial."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.learned_relation import predict_combined, residual_state
from fakeddit_v3.pair_auxiliary import descriptor_interaction, fit_auxiliary, restore_auxiliary
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def summarize(records):
    result = []
    for task, method, reg in sorted({(r["task"], r["method"], r["regularization"]) for r in records}):
        rows = [r for r in records if (r["task"], r["method"], r["regularization"]) == (task, method, reg)]
        values = [r["metrics"]["macro_f1"] for r in rows]
        result.append(
            dict(
                task=task,
                method=method,
                regularization=reg,
                seeds=[r["seed"] for r in rows],
                macro_f1_mean=float(np.mean(values)),
                macro_f1_std=float(np.std(values, ddof=1)) if len(rows) > 1 else None,
                recall=np.mean([r["metrics"]["recall"] for r in rows], axis=0).tolist(),
                fit_seconds=sum(r["fit_seconds"] for r in rows),
                inference_seconds=sum(r["inference_seconds"] for r in rows),
            )
        )
    return result


def execute(config_path, output):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"] or cfg["tasks"] != ["2way", "6way"]:
        raise ValueError("Locked dev-only two-task protocol required")
    study, source = Path(ref["study"]), Path(cfg["base_source"])
    verify_files(source)
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    plan = read_json(source / "plan.json")
    if (
        train["cohort"] != dev["cohort"]
        or dev["cohort"] != ref["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
        or plan["train_fingerprint"] != train["fingerprint"]
        or plan["dev_fingerprint"] != dev["fingerprint"]
        or plan["dev_ids"] != dev["ids"]
    ):
        raise ValueError("Source identity or support/query overlap mismatch")
    training = read_json(source / "support_training.json")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    lookup = {key: i for i, key in enumerate(train["ids"])}
    records, scores, training_audit, branches, swaps = [], {}, {}, {}, {}
    shuffle = derangement(dev["group_ids"], 101)
    with exclusive_output(output) as out:
        (out / "models").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                cohort=dev["cohort"],
                dev_ids=dev["ids"],
                support=plan["support"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                zero_new_encodings=True,
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path(config_path),
                        Path("src/fakeddit_v3/pair_auxiliary.py"),
                        source / "checksums.json",
                    ]
                },
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=(dev["labels"] > 0).astype(int).tolist(),
            ),
        )
        np.savez_compressed(out / "diagnostic_permutation.npz", title_indices=shuffle)

        def record(key, task, method, z, seed=0, reg=-1.0, fit=0.0, infer=0.0):
            truth = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            fn = metrics if task == "6way" else binary_metrics
            scores[key] = z
            records.append(
                dict(
                    key=key,
                    task=task,
                    method=method,
                    seed=seed,
                    regularization=reg,
                    metrics=fn(truth, z.argmax(1)),
                    fit_seconds=fit,
                    inference_seconds=infer,
                    calibration_status="not_fitted",
                    evidence_status="not_computed",
                )
            )

        for task in cfg["tasks"]:
            anchors = (ai, at) if task == "6way" else tuple(map(group_anchors, (ai, at)))
            native = 100 * (0.75 * dev["v"] @ anchors[0].T + 0.25 * dev["t"] @ anchors[1].T)
            record(f"zero_{task}_baseline", task, "zero_baseline", native)
            for control in [False, True]:
                started = time.perf_counter()
                delta = descriptor_interaction(
                    dev["v"],
                    dev["t"],
                    proto["image"],
                    proto["title"],
                    task=task,
                    shuffled=control,
                    beta=cfg["zero_beta"],
                )
                z = native + 100 * cfg["zero_correction_weight"] * delta
                record(
                    f"zero_{task}_interaction_{control}",
                    task,
                    "zero_shuffled_descriptors" if control else "zero_descriptor_interaction",
                    z,
                    infer=time.perf_counter() - started,
                )
                branches[f"zero_{task}_{control}_delta"] = delta
            for seed in cfg["seeds"]:
                name = f"{task}_{seed}"
                info = training[name]
                ids = plan["support"][task][str(seed)]
                if info["ids"] != ids:
                    raise ValueError("Support order mismatch")
                ix = np.array([lookup[k] for k in ids])
                groups = [train["group_ids"][i] for i in ix]
                folds = np.asarray(info["folds"])
                if any(len(set(folds[np.asarray(groups) == g])) != 1 for g in set(groups)):
                    raise ValueError("OOF splits a source group")
                y = train["labels"][ix] if task == "6way" else (train["labels"][ix] > 0).astype(int)
                v, t = train["v"][ix], train["t"][ix]
                with np.load(source / "base" / f"{name}.npz", allow_pickle=False) as data:
                    base = {k: data[k] for k in data.files}
                z0 = predict_affine(base, probe_features(dev["v"], dev["t"], "vtr_raw"))
                with np.load(source / "scores.npz", allow_pickle=False) as old:
                    np.testing.assert_array_equal(z0.argmax(1), old[f"baseline_{name}"].argmax(1))
                    np.testing.assert_allclose(z0, old[f"baseline_{name}"], atol=5e-4)
                record(f"few_{name}_baseline", task, "few_baseline", z0, seed=seed)
                for reg in cfg["regularization"]:
                    for mode in cfg["few_modes"]:
                        key = f"few_{name}_{mode}_reg{reg}"
                        started = time.perf_counter()
                        model, audit = fit_auxiliary(
                            v,
                            t,
                            y,
                            np.asarray(info["oof_logits"]),
                            groups,
                            seed,
                            mode=mode,
                            regularization=reg,
                            rank=cfg["rank"],
                            epochs=cfg["epochs"],
                            lr=cfg["lr"],
                            auxiliary_weight=cfg["auxiliary_weight"],
                        )
                        elapsed = time.perf_counter() - started
                        count = sum(p.numel() for p in model.parameters())
                        if count > cfg["maximum_parameters"]:
                            raise ValueError("Parameter budget exceeded")
                        spec = dict(dim=v.shape[1], classes=base["weight"].shape[0], rank=cfg["rank"])
                        np.savez_compressed(out / "models" / f"{key}.npz", **residual_state(model))
                        with np.load(out / "models" / f"{key}.npz", allow_pickle=False) as data:
                            restored = restore_auxiliary(spec, data)
                        started = time.perf_counter()
                        pred = predict_combined(base, model, dev["v"], dev["t"])
                        infer = time.perf_counter() - started
                        np.testing.assert_array_equal(
                            model.predict(dev["v"], dev["t"]), restored.predict(dev["v"], dev["t"])
                        )
                        record(key, task, mode, pred["logits"], seed=seed, reg=reg, fit=elapsed, infer=infer)
                        branches[key] = pred["contributions"]
                        # Same perturbation for every method; not a new labelled evaluation set.
                        swaps[key] = predict_combined(base, model, dev["v"], dev["t"][shuffle])["logits"]
                        training_audit[key] = dict(
                            spec=spec, parameters=count, auxiliary=audit, support_ids=ids
                        )
                print("Completed", task, seed, flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "branches.npz", **branches)
        np.savez_compressed(out / "swapped_scores.npz", **swaps)
        write_json(out / "runs.json", records)
        write_json(out / "training.json", training_audit)
        summary = summarize(records)
        write_json(out / "summary.json", summary)
        with np.load(out / "scores.npz", allow_pickle=False) as data:
            for row in records:
                task = row["task"]
                truth = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
                assert (metrics if task == "6way" else binary_metrics)(
                    truth, data[row["key"]].argmax(1)
                ) == row["metrics"]
        write_json(
            out / "verification.json",
            dict(
                metric_replays=len(records),
                head_replays=len(training_audit),
                branch_sums_verified=True,
                test_opened=False,
                artifact_bytes_before_checksums=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
            ),
        )
        seal_files(out)
    return summary


def review(output):
    """Reload every classifier and replay scores/metrics without fitting."""
    output = Path(output)
    verify_files(output)
    plan = read_json(output / "plan.json")
    cfg = plan["config"]
    ref = read_json(cfg["reference_config"])
    source = Path(cfg["base_source"])
    verify_files(source)
    if file_hash(source / "checksums.json") != plan["source"][str(source / "checksums.json")]:
        raise ValueError("Source classifier artifact changed")
    dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
    if dev["ids"] != plan["dev_ids"] or dev["fingerprint"] != plan["dev_fingerprint"]:
        raise ValueError("Query identity changed")
    pair_diagnostics = []
    runs = read_json(output / "runs.json")
    training = read_json(output / "training.json")
    truth = read_json(output / "truth.json")
    with np.load(output / "diagnostic_permutation.npz", allow_pickle=False) as data:
        ix = data["title_indices"]
    np.testing.assert_array_equal(np.sort(ix), np.arange(len(dev["ids"])))
    if any(dev["group_ids"][i] == dev["group_ids"][j] for i, j in enumerate(ix)):
        raise ValueError("Invalid group derangement")
    with (
        np.load(output / "scores.npz", allow_pickle=False) as scores,
        np.load(output / "swapped_scores.npz", allow_pickle=False) as swapped,
        np.load(output / "branches.npz", allow_pickle=False) as terms,
    ):
        for row in runs:
            key, task = row["key"], row["task"]
            fn = metrics if task == "6way" else binary_metrics
            if fn(np.asarray(truth["labels_" + task]), scores[key].argmax(1)) != row["metrics"]:
                raise ValueError("Metric replay failed")
            if key not in training:
                continue
            audit = training[key]
            with np.load(output / "models" / (key + ".npz"), allow_pickle=False) as data:
                model = restore_auxiliary(audit["spec"], data)
            with np.load(source / "base" / f"{task}_{row['seed']}.npz", allow_pickle=False) as data:
                base = {k: data[k] for k in data.files}
            for titles, expected in [(dev["t"], scores[key]), (dev["t"][ix], swapped[key])]:
                z = predict_affine(base, probe_features(dev["v"], titles, "vtr_raw")) + model.predict(
                    dev["v"], titles
                )
                np.testing.assert_allclose(z, expected, atol=1e-8)
            np.testing.assert_allclose(terms[key].sum(1), scores[key], atol=1e-8)
            with torch.inference_mode():
                a = torch.tensor(dev["v"], dtype=torch.float32)
                b = torch.tensor(dev["t"], dtype=torch.float32)
                original_pair = model.pair_output(model.latent(a, b)).ravel().numpy()
                swapped_pair = model.pair_output(model.latent(a, b[ix])).ravel().numpy()
            n = len(a)
            ranks = rankdata(np.r_[original_pair, swapped_pair])
            auc = (ranks[:n].sum() - n * (n + 1) / 2) / n**2
            pair_diagnostics.append(
                dict(
                    key=key,
                    task=task,
                    method=row["method"],
                    seed=row["seed"],
                    regularization=row["regularization"],
                    source_pair_auc=float(auc),
                )
            )
    summary = summarize(runs)
    if summary != read_json(output / "summary.json"):
        raise ValueError("Summary replay failed")
    return dict(
        metric_records=len(runs),
        classifiers=len(training),
        swapped_replays=len(training),
        branch_sums=len(training),
        test_opened=False,
        status="pass",
        pair_diagnostics=pair_diagnostics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fakeddit_v3/pair_auxiliary_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.review:
            print(review(args.output))
        else:
            for row in execute(args.config, args.output):
                print(row)
