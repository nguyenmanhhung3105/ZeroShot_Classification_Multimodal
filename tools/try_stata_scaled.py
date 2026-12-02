"""Bound StatA corrections on all saved factorial cells; reuse main classifiers unchanged."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.legacy_fusion import factorial_summary, scale_safe_stata


def execute(config_path, output):
    cfg = read_json(config_path)
    if cfg["test_enabled"] is not False:
        raise ValueError("Dev-only follow-up required")
    parent = Path(cfg["source"])
    verify_files(parent)
    truth = read_json(parent / "truth.json")
    original = read_json(parent / "runs.json")
    records, predictions, ratios = [], {}, {}
    by_key = {r["key"]: r for r in original}
    with (
        np.load(parent / "scores.npz", allow_pickle=False) as scores,
        np.load(parent / "stata_shared.npz", allow_pickle=False) as stata,
    ):
        for row in original:
            if row["method"] not in {"graph_stata_delta", "prior_covariance_stata_delta"}:
                continue
            base = row.get("base_head")
            if base is None:
                base = next(
                    r["key"]
                    for r in original
                    if r["task"] == row["task"]
                    and r["method"] == "augmented_graph"
                    and r["family"] == row["family"]
                    and r["prompt_seed"] == row["prompt_seed"]
                )
            prior, post = [stata[row["shared_stata"] + "_" + name] for name in ["prior", "posterior"]]
            result = scale_safe_stata(scores[base], prior, post, cfg["relative_weight"])
            z = result["logits"]
            bound = cfg["relative_weight"] * np.linalg.norm(
                scores[base] - scores[base].mean(1, keepdims=True), axis=1
            )
            if np.any(np.linalg.norm(result["adjustment"], axis=1) > bound + 1e-10):
                raise ValueError("Correction exceeded declared bound")
            key = row["key"] + "_scaled"
            predictions[key], ratios[key] = z, result["ratio"]
            metric = metrics if row["task"] == "6way" else binary_metrics
            records.append(
                {
                    **row,
                    "key": key,
                    "method": row["method"] + "_scaled",
                    "parent_record": row["key"],
                    "base_record": base,
                    "base_method": by_key[base]["method"],
                    "metrics": metric(truth["labels_" + row["task"]], z.argmax(1)),
                    "correction_ratio_mean": float(result["ratio"].mean()),
                    "correction_downscaled_fraction": float((result["ratio"] < 1).mean()),
                    "evidence_status": "not_computed",
                    "calibration_status": "not_fitted",
                }
            )
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                parent_checksums_sha256=file_hash(parent / "checksums.json"),
                test_opened=False,
                fits=0,
                encodings=0,
                independent_validation=False,
                code_sha256=file_hash(Path(__file__)),
                core_sha256=file_hash("src/fakeddit_v3/legacy_fusion.py"),
            ),
        )
        write_json(out / "truth.json", truth)
        write_json(out / "runs.json", records)
        write_json(out / "summary.json", factorial_summary(records))
        np.savez_compressed(out / "scores.npz", **predictions)
        np.savez_compressed(out / "correction_scales.npz", **ratios)
        with np.load(out / "scores.npz", allow_pickle=False) as saved:
            for row in records:
                metric = metrics if row["task"] == "6way" else binary_metrics
                if metric(truth["labels_" + row["task"]], saved[row["key"]].argmax(1)) != row["metrics"]:
                    raise ValueError("Scale-safe metric replay failed")
        write_json(
            out / "status.json",
            dict(
                status="complete",
                metrics_replayed=len(records),
                automatic_promotion=False,
                test_opened=False,
                new_fits=0,
                new_encodings=0,
            ),
        )
        seal_files(out)
    print("Scale-safe StatA", len(records), "cells; no new fitting or encoding", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/stata_scale_safe_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    execute(args.config, args.output)
