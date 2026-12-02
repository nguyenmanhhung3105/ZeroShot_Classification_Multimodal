"""Bounded scoring-only diagnostic on retained legacy dev features; no raw data/model access."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.evaluation import binary_metrics_from_six, metrics
from fakeddit_v3.zeroshot import load_prototypes, predict


def run(output):
    source = Path(
        "archive/legacy_v2_20261129/results/final/kaggle/fakeddit_fewshot_support_min5_f3fa1b84f8d6/run"
    )
    prior = Path("artifacts/fakeddit_v3/cross_cohort_trials/v1_on_legacy_min5_20261130")
    study = Path("artifacts/fakeddit_v3/studies/20261130T124439Z_fakeddit_zs_v2")
    meta, old_plan = read_json(source / "run.json"), read_json(prior / "plan.json")
    verify_files(prior)
    if meta.get("split") != "dev" or meta.get("samples") != 3000 or meta.get("mode") != "full":
        raise ValueError("Expected retained 3000-query legacy dev")
    if read_json(source / "completed.json")["run_sha256"] != file_hash(source / "run.json"):
        raise ValueError("Legacy completion mismatch")
    features_hash = file_hash(source / "features.npz")
    if (
        features_hash != meta["output_sha256"]["features.npz"]
        or features_hash != old_plan["source_features_sha256"]
    ):
        raise ValueError("Legacy feature checksum mismatch")
    if meta["dev_cohort"] != old_plan["cohort"]:
        raise ValueError("Legacy cohort mismatch")
    # Access only dev arrays; train arrays/support sets are not loaded or fitted.
    with np.load(source / "features.npz", allow_pickle=False) as data:
        v, t, ids = data["dev_image"], data["dev_title"], data["dev_ids"].astype(str).tolist()
    labels = np.asarray(read_json(prior / "labels.json"))
    if ids != read_json(prior / "ids.json") or len(ids) != len(set(ids)) or len(ids) != len(labels):
        raise ValueError("Legacy ID/order/labels mismatch")
    bank = read_json("configs/fakeddit_v3/zeroshot_bank_v2.json")
    proto = load_prototypes(study / "prototypes", bank)
    runtime, encoder = meta["model_runtime"], proto["metadata"]["identity"]["encoder"]
    for key in ["architecture", "tokenizer", "context_length", "dtype"]:
        if runtime[key] != encoder[key]:
            raise ValueError("Legacy/new declared encoder mismatch: " + key)
    if runtime["pretrained"] != "metaclip2_worldwide" or runtime["image_size"] != [224, 224]:
        raise ValueError("Unexpected legacy backbone/preprocessing")
    config = read_json("configs/fakeddit_v3/zeroshot_v3.json")
    methods = config["methods"] + ["relation_only", "adaptive_vtr"]
    report = {}
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                purpose="current_v2_bank_v3_scoring_on_retained_legacy_dev",
                n=len(ids),
                cohort=meta["dev_cohort"],
                feature_sha256=features_hash,
                bank=digest(bank),
                methods=methods,
                config=config,
                legacy_runtime=runtime,
                prototype_encoder=encoder,
                compatibility="Declared model/tokenizer/context/dtype match; legacy checkpoint/tokenizer byte hashes unavailable. Not production cache compatibility.",
                labels_used_for_fitting=False,
                support_used=False,
                backbone_loaded=False,
                images_encoded=False,
                train=False,
                test_opened=False,
            ),
        )
        write_json(stage / "ids.json", ids)
        write_json(stage / "labels.json", labels.tolist())
        for method in methods:
            out = predict(v, t, proto, method, scale=config["routing_scale"], floor=config["routing_floor"])
            pred = out["scores"].argmax(1)
            six, binary = metrics(labels, pred), binary_metrics_from_six(labels, pred)
            folder = stage / method
            folder.mkdir()
            np.savez_compressed(folder / "scores.npz", **out)
            write_json(folder / "metrics.json", six)
            write_json(folder / "binary_metrics.json", binary)
            report[method] = dict(
                six_way=six, derived_binary=binary, predicted_counts=np.bincount(pred, minlength=6).tolist()
            )
        write_json(stage / "comparison.json", report)
        with (stage / "summary.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(
                [
                    "method",
                    "n",
                    "six_macro_f1",
                    "six_accuracy",
                    "binary_macro_f1",
                    "binary_balanced_accuracy",
                    "recall_real",
                    "recall_fake",
                ]
            )
            for method, value in report.items():
                six, binary = value["six_way"], value["derived_binary"]
                writer.writerow(
                    [
                        method,
                        len(ids),
                        six["macro_f1"],
                        six["accuracy"],
                        binary["macro_f1"],
                        binary["balanced_accuracy"],
                        *binary["recall"],
                    ]
                )
        seal_files(stage)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.output)
