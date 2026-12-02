"""Replay current+legacy method comparisons and screen paired gains without seed selection."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import predict_graph, restore_graph
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import (
    apply_stata_delta,
    batch_stata,
    factorial_summary,
    paired_space,
    scale_safe_stata,
)
from fakeddit_v3.workflow import feature_block


def paired_comparison(rows, baseline, policy, support_seeds):
    """Average prompt/group factors, but retain all support seeds for the dev screen."""
    deltas, recall = [], []
    seed_gains = {}
    for row in rows:
        matched = [
            b
            for b in baseline
            if b["seed"] == row["seed"]
            and (b["grouping_seed"] is None or b["grouping_seed"] == row["grouping_seed"])
        ]
        if not matched:
            raise ValueError("Missing paired baseline cell")
        delta = row["metrics"]["macro_f1"] - np.mean([b["metrics"]["macro_f1"] for b in matched])
        deltas.append(float(delta))
        recall.append(
            np.asarray(row["metrics"]["recall"]) - np.mean([b["metrics"]["recall"] for b in matched], axis=0)
        )
    for seed in support_seeds if rows[0]["phase"] == "few" else []:
        seed_gains[str(seed)] = float(
            np.mean([d for d, r in zip(deltas, rows, strict=True) if r["seed"] == seed])
        )
    mean = float(np.mean(deltas))
    recall_delta = np.mean(recall, axis=0)
    stability = (
        (len(seed_gains) == policy["required_seed_wins"] and all(d > 0 for d in seed_gains.values()))
        if seed_gains
        else all(d > 0 for d in deltas)
    )
    return dict(
        mean_gain=mean,
        seed_gains=seed_gains,
        worst_cell_gain=float(min(deltas)),
        recall_delta=recall_delta.tolist(),
        cells=len(rows),
        passes_dev_screen=bool(
            mean >= policy["minimum_mean_gain"]
            and stability
            and recall_delta.min() >= -policy["maximum_recall_drop"]
        ),
    )


def review(source, output):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    cfg = plan["config"]
    ref = read_json(cfg["reference_config"])
    train = feature_block(ref["dataset"], Path(ref["study"]) / "train_cache", "train")
    dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
    if (
        plan["test_opened"] is not False
        or train["fingerprint"] != plan["train_fingerprint"]
        or dev["fingerprint"] != plan["dev_fingerprint"]
        or dev["ids"] != plan["dev_ids"]
    ):
        raise ValueError("Replay data identity mismatch")
    truth = read_json(source / "truth.json")
    records = read_json(source / "runs.json")
    np.testing.assert_array_equal(truth["labels_6way"], dev["labels"])
    expected_summary = factorial_summary(records)
    if expected_summary != read_json(source / "summary.json"):
        raise ValueError("Factorial seed summary mismatch")
    counts = dict(metrics=0, heads=0, graphs=0, composite_predictions=0, independently_rerun_stata_batches=0)
    raw = probe_features(dev["v"], dev["t"], "vtr_raw")
    specs = read_json(source / "bank_specs.json")
    with (
        np.load(source / "scores.npz", allow_pickle=False) as score_file,
        np.load(source / "stata_shared.npz", allow_pickle=False) as shared,
        np.load(source / "anchors.npz", allow_pickle=False) as anchors,
        np.load(source / "branch_contributions.npz", allow_pickle=False) as branches,
    ):
        for row in records:
            z = score_file[row["key"]]
            metric = metrics if row["task"] == "6way" else binary_metrics
            if metric(truth["labels_" + row["task"]], z.argmax(1)) != row["metrics"]:
                raise ValueError("Metric replay failed: " + row["key"])
            counts["metrics"] += 1
            if row["phase"] == "few" and row["method"] == "augmented_prior_covariance":
                with np.load(source / "heads" / (row["key"] + ".npz"), allow_pickle=False) as model:
                    np.testing.assert_array_equal(predict_affine(model, raw), z)
                np.testing.assert_allclose(branches[row["key"]].sum(1), z, atol=1e-10)
                counts["heads"] += 1
            if row["method"] in {"prior_covariance_stata_delta", "graph_stata_delta"}:
                base = row.get("base_head")
                if base is None:
                    base = next(
                        r["key"]
                        for r in records
                        if r["task"] == row["task"]
                        and r["method"] == "augmented_graph"
                        and r["family"] == row["family"]
                        and r["prompt_seed"] == row["prompt_seed"]
                    )
                prior = shared[row["shared_stata"] + "_prior"]
                posterior = shared[row["shared_stata"] + "_posterior"]
                np.testing.assert_array_equal(
                    apply_stata_delta(score_file[base], prior, posterior, cfg["stata"]["correction_weight"]),
                    z,
                )
                counts["composite_predictions"] += 1
        checked_families = set()
        for task, entries in specs.items():
            for bank in entries:
                name = f"{task}_{bank['family']}_p{bank['prompt_seed']}"
                ai, at = anchors[name + "_image"], anchors[name + "_title"]
                x, _ = paired_space(train["v"], train["t"], ai, at, cfg["image_weight"])
                q, a = paired_space(dev["v"], dev["t"], ai, at, cfg["image_weight"])
                with np.load(source / "graphs" / (name + ".npz"), allow_pickle=False) as state:
                    gz = predict_graph(restore_graph(state, x), q)
                gl = np.log(gz) - np.log(gz.sum(1, keepdims=True))
                record = next(
                    r
                    for r in records
                    if r["task"] == task
                    and r["method"] == "augmented_graph"
                    and r["family"] == bank["family"]
                    and r["prompt_seed"] == bank["prompt_seed"]
                )
                np.testing.assert_array_equal(gl, score_file[record["key"]])
                counts["graphs"] += 1
                if (task, bank["family"]) in checked_families:
                    continue
                checked_families.add((task, bank["family"]))
                for g in cfg["grouping_seeds"]:
                    args = {k: v for k, v in cfg["stata"].items() if k != "correction_weight"}
                    for prefix, features, proto in [
                        (name + f"_g{g}", q, a),
                        (name + f"_image_g{g}", dev["v"], anchors[name + "_replacement"]),
                    ]:
                        result = batch_stata(features, proto, g, **args)
                        np.testing.assert_array_equal(result["posterior"], shared[prefix + "_posterior"])
                        counts["independently_rerun_stata_batches"] += 1
    comparisons = []
    methods = {
        "zero": ["augmented_graph", "graph_stata_delta"],
        "few": ["augmented_prior_covariance", "prior_covariance_stata_delta"],
    }
    for task in cfg["tasks"]:
        for phase in ["zero", "few"]:
            base_method = methods[phase][0]
            native = [
                r
                for r in records
                if r["task"] == task
                and r["phase"] == phase
                and r["method"] == base_method
                and r["family"] == "native"
            ]
            for method in methods[phase]:
                for family in ["native", "dclip", "waffle", "waffle_semantic"]:
                    rows = [
                        r
                        for r in records
                        if r["task"] == task
                        and r["phase"] == phase
                        and r["method"] == method
                        and r["family"] == family
                    ]
                    result = paired_comparison(rows, native, cfg["promotion"], cfg["support_seeds"])
                    comparison = dict(
                        task=task,
                        phase=phase,
                        method=method,
                        family=family,
                        baseline=base_method + "_native",
                        **result,
                    )
                    if method != base_method:
                        native_stata = [
                            r
                            for r in records
                            if r["task"] == task
                            and r["phase"] == phase
                            and r["method"] == method
                            and r["family"] == "native"
                        ]
                        comparison["incremental_prompt_vs_native_stata"] = paired_comparison(
                            rows, native_stata, cfg["promotion"], cfg["support_seeds"]
                        )
                    comparisons.append(comparison)
    size = sum(p.stat().st_size for p in source.rglob("*") if p.is_file())
    with exclusive_output(output) as out:
        write_json(
            out / "audit.json",
            dict(
                source=str(source),
                source_checksums_sha256=file_hash(source / "checksums.json"),
                replay=counts,
                artifact_bytes=size,
                comparisons=comparisons,
                selected_candidate=None,
                automatic_promotion=False,
                independent_validation=False,
                test_opened=False,
                calibration_fitted=False,
                intervention_evidence_computed=False,
                warning="StatA variants access unlabeled query batches. Seed marginal std is not an independent CI.",
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    print("Replay", counts, "artifact MiB", round(size / 1024**2, 2), flush=True)
    for row in comparisons:
        print(
            row["task"],
            row["phase"],
            row["method"],
            row["family"],
            "gain_pp",
            round(100 * row["mean_gain"], 3),
            "screen",
            row["passes_dev_screen"],
            flush=True,
        )


def review_scaled(source, output):
    source = Path(source)
    verify_files(source)
    plan = read_json(source / "plan.json")
    parent = Path(plan["config"]["source"])
    verify_files(parent)
    if file_hash(parent / "checksums.json") != plan["parent_checksums_sha256"]:
        raise ValueError("Scaled-transfer parent changed")
    cfg = read_json(parent / "plan.json")["config"]
    truth = read_json(source / "truth.json")
    if truth != read_json(parent / "truth.json"):
        raise ValueError("Scaled query truth/order mismatch")
    original, records = read_json(parent / "runs.json"), read_json(source / "runs.json")
    if factorial_summary(records) != read_json(source / "summary.json"):
        raise ValueError("Scaled factorial summary mismatch")
    with (
        np.load(parent / "scores.npz", allow_pickle=False) as bases,
        np.load(parent / "stata_shared.npz", allow_pickle=False) as shared,
        np.load(source / "scores.npz", allow_pickle=False) as saved,
        np.load(source / "correction_scales.npz", allow_pickle=False) as ratios,
    ):
        for row in records:
            prior, posterior = [shared[row["shared_stata"] + "_" + k] for k in ["prior", "posterior"]]
            result = scale_safe_stata(
                bases[row["base_record"]], prior, posterior, plan["config"]["relative_weight"]
            )
            np.testing.assert_array_equal(result["logits"], saved[row["key"]])
            np.testing.assert_array_equal(result["ratio"], ratios[row["key"]])
            metric = metrics if row["task"] == "6way" else binary_metrics
            if metric(truth["labels_" + row["task"]], saved[row["key"]].argmax(1)) != row["metrics"]:
                raise ValueError("Scaled metric mismatch")
    comparisons = []
    for task in cfg["tasks"]:
        for phase, method in [("zero", "augmented_graph"), ("few", "augmented_prior_covariance")]:
            base = [
                r
                for r in original
                if r["task"] == task
                and r["phase"] == phase
                and r["method"] == method
                and r["family"] == "native"
            ]
            for family in ["native", "dclip", "waffle", "waffle_semantic"]:
                rows = [
                    r for r in records if r["task"] == task and r["phase"] == phase and r["family"] == family
                ]
                comparisons.append(
                    dict(
                        task=task,
                        phase=phase,
                        family=family,
                        **paired_comparison(rows, base, cfg["promotion"], cfg["support_seeds"]),
                    )
                )
    with exclusive_output(output) as out:
        write_json(
            out / "audit.json",
            dict(
                source=str(source),
                metrics_replayed=len(records),
                scaled_logits_replayed=len(records),
                comparisons=comparisons,
                automatic_promotion=False,
                calibration_fitted=False,
                test_opened=False,
                independent_validation=False,
                parent_source=str(parent),
                source_checksums_sha256=file_hash(source / "checksums.json"),
                artifact_bytes=sum(p.stat().st_size for p in source.rglob("*") if p.is_file()),
            ),
        )
        seal_files(out)
    print("Scale-safe replay", len(records), flush=True)
    for row in comparisons:
        print(
            row["task"],
            row["phase"],
            row["family"],
            "gain_pp",
            round(100 * row["mean_gain"], 3),
            "screen",
            row["passes_dev_screen"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(limits=4):
        (review_scaled if args.scaled else review)(args.source, args.output)
