"""Apply archived prompt ideas and batch StatA to current dev-only graph/VTR candidates."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.block_heads import branch_contributions, fit_semantic_covariance
from fakeddit_v3.common import (
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import (
    apply_stata_delta,
    batch_stata,
    blend_anchors,
    factorial_summary,
    paired_space,
    prompt_means,
)
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def load_context(config_path):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["support_seeds"] != ref["seeds"]:
        raise ValueError("Fixed dev-only protocol required")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Training/query source mismatch or overlapping groups")
    for name in ["prepared", "baseline", "graph_baseline", "prompt_source"]:
        verify_files(cfg[name])
    support = read_json(Path(cfg["prepared"]) / "plan.json")
    if support["dev_ids"] != dev["ids"] or support["cohort"] != dev["cohort"]:
        raise ValueError("Locked query/support identity mismatch")
    if any(
        read_json(Path(cfg[k]) / "truth.json")["ids"] != dev["ids"] for k in ["baseline", "graph_baseline"]
    ):
        raise ValueError("Baseline query order mismatch")
    source = Path(cfg["prompt_source"])
    old = read_json(source / "plan.json")
    prompt_encoder = read_json(source / "encoder.json")
    encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
        if encoder[key] != prompt_encoder[key]:
            raise ValueError("Prompt/query semantic encoder mismatch: " + key)
    if old["cohort"] != dev["cohort"] or old["test_enabled"] is not False:
        raise ValueError("Legacy prompt cache provenance mismatch")
    with np.load(source / "text_features.npz", allow_pickle=False) as saved:
        vectors = saved["vectors"].copy()
    if vectors.shape != (len(old["texts"]), train["v"].shape[1]):
        raise ValueError("Prompt vector identity/shape mismatch")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    lookup = {text: i for i, text in enumerate(old["texts"])}
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    current = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    baseline_parity = {}
    # Validate both native tasks before any new head fit. Cached prompt runtimes can
    # differ below1e-6; predictions must agree exactly and the measured error is recorded.
    with np.load(Path(cfg["baseline"]) / "scores.npz", allow_pickle=False) as frozen_scores:
        for task in cfg["tasks"]:
            ai, at = current if task == "6way" else map(group_anchors, current)
            q, a = paired_space(dev["v"], dev["t"], ai, at, cfg["image_weight"])
            z = np.asarray(q, dtype=float) @ np.asarray(a, dtype=float).T
            expected = frozen_scores[f"zero_{task}_center"]
            np.testing.assert_allclose(z, expected, atol=cfg["baseline_cosine_atol"], rtol=0)
            np.testing.assert_array_equal(z.argmax(1), expected.argmax(1))
            baseline_parity[task] = dict(
                max_score_error=float(np.abs(z - expected).max()), predictions_identical=True
            )
    banks = {}
    for task in cfg["tasks"]:
        ai, at = current if task == "6way" else map(group_anchors, current)
        trials = [r for r in old["trials"] if r["task"] == task]
        if sorted(r["seed"] for r in trials if r["method"] == "waffle") != cfg["prompt_seeds"]:
            raise ValueError("Use all seven locked prompt seeds")
        means = {}
        for trial in trials:
            means[(trial["method"], trial["seed"])] = prompt_means(vectors, lookup, trial)
        entries = [dict(family="native", prompt_seed=None, image=ai, title=at, raw_image=ai, replacement=ai)]
        for (family, seed), raw in means.items():
            variants = [(family, unit(raw), raw)]
            if family == "waffle":
                semantic = blend_anchors(raw, means[("dclip", None)], cfg["waffle_semantic_weight"])
                variants.append(("waffle_semantic", semantic, semantic))
            for name, anchor, raw_anchor in variants:
                entries.append(
                    dict(
                        family=name,
                        prompt_seed=seed,
                        image=blend_anchors(ai, anchor, cfg["legacy_prior_weight"]),
                        title=at,
                        raw_image=raw_anchor,
                        replacement=anchor,
                    )
                )
        banks[task] = entries
    plan = dict(
        config=cfg,
        cohort=dev["cohort"],
        dev_ids=dev["ids"],
        train_ids=train["ids"],
        support=support["support"],
        train_fingerprint=train["fingerprint"],
        dev_fingerprint=dev["fingerprint"],
        prompt_vectors_sha256=file_hash(source / "text_features.npz"),
        prompt_plan_sha256=file_hash(source / "plan.json"),
        unique_prompt_count=len(vectors),
        prompt_encoder=prompt_encoder,
        feature_encoder=encoder,
        test_opened=False,
        image_encodings=0,
        text_encodings=0,
        calibration_status="not_fitted",
        evidence_status="not_computed",
        learning_regimes="Inductive graph, support-only head, and separate transductive UNLABELED dev-batch StatA.",
        legacy_binary_permutation=[1, 0],
        native_baseline_parity=baseline_parity,
        source={
            str(p): file_hash(p)
            for p in [
                Path(__file__),
                Path(config_path),
                Path("src/fakeddit_v3/legacy_fusion.py"),
                Path("src/fakeddit_v3/graph_reference.py"),
                Path("src/fakeddit_v3/block_heads.py"),
                Path("archive/legacy_v2_20261129/src/vlm_project/adaptation.py"),
                Path("archive/legacy_v2_20261129/src/vlm_project/waffle_stata.py"),
            ]
        },
    )
    return cfg, train, dev, banks, plan


def execute(config_path, output, prepare_only=False):
    cfg, train, dev, banks, plan = load_context(config_path)
    torch.set_num_threads(1)
    index = {key: i for i, key in enumerate(train["ids"])}
    raw = probe_features(dev["v"], dev["t"], "vtr_raw")
    records, scores, shared, contributions, groups, bank_arrays, graph_logits = [], {}, {}, {}, {}, {}, {}
    with exclusive_output(output) as out:
        write_json(out / "plan.json", plan)
        specs = {
            task: [
                {k: v for k, v in bank.items() if k not in {"image", "title", "raw_image", "replacement"}}
                for bank in entries
            ]
            for task, entries in banks.items()
        }
        write_json(out / "bank_specs.json", specs)
        if prepare_only:
            write_json(
                out / "status.json",
                dict(
                    status="prepared_only",
                    heads_fitted=0,
                    test_opened=False,
                    expected_head_fits=sum(map(len, banks.values())) * len(cfg["support_seeds"]),
                    prompt_vectors_reused=plan["unique_prompt_count"],
                ),
            )
            seal_files(out)
            return
        (out / "heads").mkdir()
        (out / "graphs").mkdir()
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=(dev["labels"] > 0).astype(int).tolist(),
            ),
        )

        def record(
            task, phase, method, bank, z, *, seed=None, grouping_seed=None, modality="image_title", **extra
        ):
            key = f"{task}_{phase}_{method}_{bank['family']}_p{bank['prompt_seed']}_s{seed}_g{grouping_seed}"
            if key in scores:
                raise ValueError("Duplicate result identity")
            z = np.asarray(z, dtype=float)
            if z.shape != (len(dev["ids"]), 6 if task == "6way" else 2) or not np.isfinite(z).all():
                raise ValueError("Invalid frozen prediction scores")
            scores[key] = z
            y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            records.append(
                dict(
                    key=key,
                    task=task,
                    phase=phase,
                    method=method,
                    family=bank["family"],
                    prompt_seed=bank["prompt_seed"],
                    seed=seed,
                    grouping_seed=grouping_seed,
                    modality=modality,
                    metrics=(metrics if task == "6way" else binary_metrics)(y, z.argmax(1)),
                    test_opened=False,
                    evidence_status="not_computed",
                    calibration_status="not_fitted",
                    **extra,
                )
            )
            return key

        for task in cfg["tasks"]:
            for bank in banks[task]:
                name = f"{task}_{bank['family']}_p{bank['prompt_seed']}"
                for k in ["image", "title", "raw_image", "replacement"]:
                    bank_arrays[name + "_" + k] = bank[k]
                x, anchors = paired_space(
                    train["v"], train["t"], bank["image"], bank["title"], cfg["image_weight"]
                )
                q, _ = paired_space(dev["v"], dev["t"], bank["image"], bank["title"], cfg["image_weight"])
                vt = np.asarray(q, dtype=float) @ np.asarray(anchors, dtype=float).T
                record(task, "zero", "augmented_vt", bank, vt, regime="inductive_zero_shot")
                record(
                    task,
                    "zero",
                    "legacy_image_reference",
                    bank,
                    dev["v"] @ bank["raw_image"].T,
                    modality="image_only",
                    regime="inductive_zero_shot",
                )
                record(
                    task,
                    "zero",
                    "legacy_unit_image_reference",
                    bank,
                    dev["v"] @ bank["replacement"].T,
                    modality="image_only",
                    regime="inductive_zero_shot",
                )
                replacement = (
                    cfg["image_weight"] * dev["v"] @ bank["replacement"].T
                    + (1 - cfg["image_weight"]) * dev["t"] @ bank["title"].T
                )
                record(
                    task, "zero", "replacement_vt_control", bank, replacement, regime="inductive_zero_shot"
                )
                start = time.perf_counter()
                graph = fit_graph(x, anchors, **cfg["graph"])
                graph_fit = time.perf_counter() - start
                start = time.perf_counter()
                gz = predict_graph(graph, q)
                graph_predict = time.perf_counter() - start
                if np.any(gz <= 0):
                    raise ValueError("Positive graph class scores required for likelihood-ratio transfer")
                gl = np.log(gz) - np.log(gz.sum(1, keepdims=True))
                graph_logits[name] = gl
                np.savez_compressed(out / "graphs" / (name + ".npz"), **pack_graph(graph))
                if bank["family"] == "native":
                    with np.load(Path(cfg["graph_baseline"]) / "scores.npz", allow_pickle=False) as old:
                        np.testing.assert_allclose(gz, old[f"meta_{task}_paired_vt"], atol=1e-12)
                    with np.load(Path(cfg["baseline"]) / "scores.npz", allow_pickle=False) as old:
                        np.testing.assert_allclose(
                            vt, old[f"zero_{task}_center"], atol=cfg["baseline_cosine_atol"], rtol=0
                        )
                        np.testing.assert_array_equal(vt.argmax(1), old[f"zero_{task}_center"].argmax(1))
                record(
                    task,
                    "zero",
                    "augmented_graph",
                    bank,
                    gl,
                    regime="unlabeled_train_inductive",
                    fit_seconds=graph_fit,
                    inference_seconds=graph_predict,
                )
                adapted = {}
                for g in cfg["grouping_seeds"]:
                    start = time.perf_counter()
                    image_batch = batch_stata(
                        dev["v"],
                        bank["replacement"],
                        g,
                        **{k: v for k, v in cfg["stata"].items() if k != "correction_weight"},
                    )
                    record(
                        task,
                        "zero",
                        "legacy_image_stata_reference",
                        bank,
                        np.log(np.maximum(image_batch["posterior"], 1e-30)),
                        grouping_seed=g,
                        modality="image_only",
                        regime="transductive_unlabeled_dev_batches",
                        adaptation_seconds=time.perf_counter() - start,
                    )
                    for part in ["prior", "posterior"]:
                        shared[name + f"_image_g{g}_" + part] = image_batch[part]
                    start = time.perf_counter()
                    batch = batch_stata(
                        q, anchors, g, **{k: v for k, v in cfg["stata"].items() if k != "correction_weight"}
                    )
                    seconds = time.perf_counter() - start
                    adapted[g] = batch
                    group_name = "grouping_" + str(g)
                    if group_name in groups:
                        np.testing.assert_array_equal(groups[group_name], batch["groups"])
                    groups[group_name] = batch["groups"]
                    for part in ["prior", "posterior"]:
                        shared[name + f"_g{g}_" + part] = batch[part]
                    post = np.log(np.maximum(batch["posterior"], 1e-30))
                    record(
                        task,
                        "zero",
                        "paired_stata",
                        bank,
                        post,
                        grouping_seed=g,
                        regime="transductive_unlabeled_dev_batches",
                        adaptation_seconds=seconds,
                        fallback_rows=batch["fallback_rows"],
                    )
                    combined = apply_stata_delta(
                        gl, batch["prior"], batch["posterior"], cfg["stata"]["correction_weight"]
                    )
                    record(
                        task,
                        "zero",
                        "graph_stata_delta",
                        bank,
                        combined,
                        grouping_seed=g,
                        regime="unlabeled_train_plus_transductive_dev",
                        shared_stata=name + f"_g{g}",
                    )
                for seed in cfg["support_seeds"]:
                    ids = plan["support"][task][str(seed)]
                    ix = [index[k] for k in ids]
                    y = train["labels"][ix] if task == "6way" else (train["labels"][ix] > 0).astype(int)
                    if not np.array_equal(np.bincount(y), np.full(6 if task == "6way" else 2, cfg["quota"])):
                        raise ValueError("Support quota changed")
                    start = time.perf_counter()
                    model = fit_semantic_covariance(
                        train["v"][ix], train["t"][ix], y, cfg["C"][task], bank["image"], bank["title"]
                    )
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    z = predict_affine(model, raw)
                    predict_seconds = time.perf_counter() - start
                    if bank["family"] == "native":
                        with np.load(Path(cfg["baseline"]) / "scores.npz", allow_pickle=False) as old:
                            np.testing.assert_allclose(z, old[f"few_{task}_center_{seed}"], atol=5e-4)
                            np.testing.assert_array_equal(
                                z.argmax(1), old[f"few_{task}_center_{seed}"].argmax(1)
                            )
                    key = record(
                        task,
                        "few",
                        "augmented_prior_covariance",
                        bank,
                        z,
                        seed=seed,
                        regime="support_only",
                        fit_seconds=fit_seconds,
                        inference_seconds=predict_seconds,
                        support_ids=ids,
                        C=cfg["C"][task],
                        parameter_count=model["weight"].size + model["bias"].size,
                    )
                    path = out / "heads" / (key + ".npz")
                    np.savez_compressed(path, **model)
                    records[-1]["artifact_bytes"] = path.stat().st_size
                    with np.load(path, allow_pickle=False) as restored:
                        np.testing.assert_array_equal(predict_affine(restored, raw), z)
                    contributions[key] = branch_contributions(model, dev["v"], dev["t"])
                    for g, batch in adapted.items():
                        combined = apply_stata_delta(
                            z, batch["prior"], batch["posterior"], cfg["stata"]["correction_weight"]
                        )
                        record(
                            task,
                            "few",
                            "prior_covariance_stata_delta",
                            bank,
                            combined,
                            seed=seed,
                            grouping_seed=g,
                            regime="support_plus_transductive_unlabeled_dev",
                            base_head=key,
                            shared_stata=name + f"_g{g}",
                            adaptation_term="Statistical correction, not semantic image evidence",
                        )
                print("Completed", name, "records", len(records), flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "anchors.npz", **bank_arrays)
        np.savez_compressed(out / "stata_shared.npz", **shared)
        np.savez_compressed(out / "groups.npz", **groups)
        np.savez_compressed(out / "branch_contributions.npz", **contributions)
        write_json(out / "runs.json", records)
        summaries = factorial_summary(records)
        write_json(out / "summary.json", summaries)
        fields = [
            "task",
            "phase",
            "method",
            "family",
            "modality",
            "cells",
            "macro_f1_mean",
            "accuracy_mean",
            "balanced_accuracy_mean",
            "seed_std",
            "prompt_seed_std",
            "grouping_seed_std",
        ]
        with (out / "comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({k: row[k] for k in fields} for row in summaries)
        write_json(
            out / "status.json",
            dict(
                status="complete",
                metric_records=len(records),
                heads_fitted=len(contributions),
                test_opened=False,
                new_backbone_encodings=0,
                calibration_fitted=False,
                independent_validation=False,
                note="Mean over factorial cells; support/prompt/group marginal variation is separate, not independent CIs. No automatic promotion.",
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/legacy_augmented_v1.json")
    p.add_argument("--output", required=True)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output, args.prepare_only)
