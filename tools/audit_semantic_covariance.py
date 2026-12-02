"""Replay frozen exploratory metrics and the selected local serving bundle; never fit or open test."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fakeddit_v3.common import (
    LABELS,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.models import load_head
from fakeddit_v3.output import validate_record
from fakeddit_v3.protocol import verify_lock
from fakeddit_v3.workflow import feature_block

ROOT = Path("artifacts/fakeddit_v3")
FAMILIES = [
    "ambiguity_refinement_v1",
    "prompt_prior_v1",
    "shared_covariance_v1",
    "composed_refinement_v1",
    "prompt_modality_prior_v3",
    "prompt_prior_support_cv_v2",
    "affine_consensus_v1",
]


def check_metrics(truth, scores, expected):
    actual = metrics(truth, scores.argmax(1))
    if set(actual) != set(expected):
        raise ValueError("Metric schema mismatch")
    for key in actual:
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-12)


def execute(output, results):
    reference = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    study = Path(reference["study"])
    train = feature_block(reference["dataset"], study / "train_cache", "train")
    dev = feature_block(reference["dataset"], study / "dev_cache", "dev", role="dev_model")
    lookup = {key: i for i, key in enumerate(train["ids"])}
    counts = dict(dev=0, zero_shot=0, support_oof=0)
    for family in FAMILIES:
        root = ROOT / "diagnostics" / family
        verify_files(root)
        plan, truth = read_json(root / "plan.json"), read_json(root / "truth.json")
        if plan["test_opened"] is not False or plan["query_ids"] != dev["ids"]:
            raise ValueError("Test enabled or dev order changed")
        np.testing.assert_array_equal(truth["labels"], dev["labels"])
        with np.load(root / "scores.npz", allow_pickle=False) as scores:
            for run in read_json(root / "runs.json"):
                check_metrics(truth["labels"], scores[run["key"]], run["metrics"])
                counts["dev"] += 1
                for cv in run.get("support_cv", []):
                    y = train["labels"][[lookup[k] for k in plan["support"][str(run["seed"])]]]
                    key = f"oof_seed{run['seed']}_strength{cv['strength']}"
                    check_metrics(y, scores[key], cv["metrics"])
                    counts["support_oof"] += 1
        if (root / "zero_metrics.json").exists():
            with np.load(root / "zero_scores.npz", allow_pickle=False) as scores:
                for key, expected in read_json(root / "zero_metrics.json").items():
                    check_metrics(truth["labels"], scores[key], expected)
                    counts["zero_shot"] += 1

    classifiers = ROOT / "classifiers/semantic_covariance_v1"
    bundle = ROOT / "demo/semantic_covariance_v1"
    for p in [classifiers, bundle]:
        verify_files(p)
    verify_lock(read_json(bundle / "protocol.json"))
    frozen = read_json(classifiers / "frozen_candidate.json")
    method = frozen["method_version"]
    selected = frozen["selection"]
    source = Path(frozen["source"])
    runs = [r for r in read_json(source / "runs.json") if r["key"] in selected["keys"]]
    baseline_source = ROOT / "diagnostics/block_regularization_v1"
    baseline_choice = read_json(baseline_source / "comparison.json")["admissible"]
    baseline = [r for r in read_json(baseline_source / "runs.json") if r["key"] in baseline_choice["keys"]]
    recall_before = np.mean([r["metrics"]["recall"] for r in baseline], 0)
    recall_after = np.mean([r["metrics"]["recall"] for r in runs], 0)
    report = read_json(classifiers / "review.json")
    checks = list(report["runs"].values())
    confidence = {
        name: {
            metric: float(np.mean([r["calibration"][name]["after"][metric] for r in checks]))
            for metric in ["nll", "brier", "ece"]
        }
        for name in ["baseline", "candidate"]
    }
    # Actual CLI image/title inference is saved separately from predictions replayed from features.
    smoke = Path("results/smoke/semantic_covariance_live_v1")
    verify_files(smoke)
    record = read_json(smoke / "result.json")
    validate_record(record)
    if record["execution_mode"] != "live_inference" or record["method_version"] != method:
        raise ValueError("Live result version/mode mismatch")
    encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    runtime = read_json(bundle / "runtime-lock.json")
    for key in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "preprocessing",
        "context_length",
    ]:
        if encoder[key] != runtime[key] or runtime[key] != record["metadata"]["encoder"][key]:
            raise ValueError("Serving assets differ from frozen feature assets")
    pos = dev["ids"].index("8klg54")
    head = load_head(bundle / "head")
    cached = head.predict(dev["v"][[pos]], dev["t"][[pos]])["logits"][0]
    np.testing.assert_allclose(cached, record["raw_logits"], atol=1e-4)
    np.testing.assert_allclose(
        sum(record["branch_contributions"]), record["raw_logits"][record["predicted_label"]], atol=1e-5
    )
    # Same batch, host and four CPU threads; timings are descriptive, not hardware guarantees.
    torch.set_num_threads(4)
    timing = {}
    for name, path in [
        ("baseline", ROOT / "classifiers/block_regularized_v1/seed_11/head"),
        ("candidate", bundle / "head"),
    ]:
        model = load_head(path)
        for _ in range(5):
            model.predict(dev["v"], dev["t"])
        durations = []
        for _ in range(30):
            start = time.perf_counter()
            model.predict(dev["v"], dev["t"])
            durations.append(time.perf_counter() - start)
        timing[name] = dict(
            median_seconds_per_batch=float(np.median(durations)),
            batch_size=len(dev["ids"]),
            head_bytes=sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
            encoder_included=False,
        )
    uncertainty = read_json(ROOT / "diagnostics/ambiguity_refinement_v1/ambiguity.json")["baseline"]
    diagnostics = list(uncertainty.values())
    summary = dict(
        method_version=method,
        status="dev_selected_pending_independent_validation",
        cohort=frozen["cohort"],
        seeds=[11, 23, 37, 53, 71],
        support_per_class=64,
        selection=selected,
        baseline_macro_f1_mean=baseline_choice["mean"],
        mean_accuracy=float(np.mean([r["metrics"]["accuracy"] for r in runs])),
        mean_balanced_accuracy=float(np.mean([r["metrics"]["balanced_accuracy"] for r in runs])),
        recall=dict(labels=LABELS, baseline=recall_before.tolist(), candidate=recall_after.tolist()),
        non_support_train={
            name: float(np.mean([r["non_support_train"][name]["macro_f1"] for r in checks]))
            for name in ["baseline", "candidate"]
        },
        confidence_after_temperature=confidence,
        ambiguity=dict(
            baseline_errors_mean=float(np.mean([r["errors"] for r in diagnostics])),
            wrong_with_gold_second_mean=float(np.mean([r["wrong_with_gold_in_top2"] for r in diagnostics])),
            lowest_margin_quartile_error=float(
                np.mean([r["margin_bins"][0]["error_rate"] for r in diagnostics])
            ),
            highest_margin_quartile_error=float(
                np.mean([r["margin_bins"][3]["error_rate"] for r in diagnostics])
            ),
            causality_established=False,
        ),
        metric_replay_counts=counts,
        serving_predictions_match=all(r["serving_predictions_match"] for r in checks),
        max_serving_logit_error=max(r["max_serving_logit_error"] for r in checks),
        live_smoke=dict(
            path=str(smoke),
            logit_cache_max_error=float(np.max(np.abs(cached - record["raw_logits"]))),
            predicted_name=record["predicted_name"],
            prediction_status=record["prediction_status"],
            reason_codes=record["prediction_reason_codes"],
            evidence_status=record["evidence_status"],
            sample_accuracy_claim=False,
        ),
        timing=timing,
        test_opened=False,
        independent_superiority=False,
        semantic_explanation_validated=False,
        no_new_classifier_labels=True,
        limitations=[
            "Repeated dev selection; not an independent test or significance claim",
            "Non-support train pool and some calibration cases were previously exposed",
            "No validated multilingual calibration or semantic explanation improvement",
            "Loopback HTTP replay test blocked by sandbox socket binding; not verified",
        ],
        references=dict(classifiers=str(classifiers), bundle=str(bundle), diagnostics=str(source)),
        code_sha256=file_hash(Path(__file__)),
    )
    with exclusive_output(output) as out:
        write_json(out / "review.json", summary)
        seal_files(out)
    with exclusive_output(results) as out:
        write_json(out / "summary.json", summary)
        write_json(out / "per_seed.json", runs)
        with (out / "comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "macro_f1", "accuracy", "balanced_accuracy", *LABELS])
            for run in runs:
                m = run["metrics"]
                writer.writerow(
                    [run["seed"], m["macro_f1"], m["accuracy"], m["balanced_accuracy"], *m["recall"]]
                )
        seal_files(out)
    print("Metric replay:", counts, "Live inference/cache logits match. Summary:", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.output, args.results)
