"""Replay derived Real/Fake evaluation from sealed six-way dev scores; no model loading."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import binary_metrics_from_six


def evaluate(source, output):
    source = Path(source).resolve()
    verify_files(source)
    config = read_json(source / "config.json")
    identity = read_json(source / "identity.json")
    if config.get("query_role") != "dev_model" or config.get("test_enabled") is not False:
        raise ValueError("Only sealed dev_model results with test disabled are accepted")
    ids = read_json(source / "ids.json")
    labels = np.asarray(read_json(source / "labels.json"))
    if len(ids) != len(set(ids)) or len(ids) != len(labels):
        raise ValueError("Invalid source sample identity")
    summary = {}
    with exclusive_output(output) as stage:
        write_json(stage / "ids.json", ids)
        write_json(stage / "labels_six.json", labels.tolist())
        write_json(
            stage / "identity.json",
            dict(
                source=str(source),
                source_identity=identity,
                source_checksums_sha256=file_hash(source / "checksums.json"),
                task="derived_binary_from_six_way_argmax",
                query_role="dev_model",
                test_opened=False,
                train=False,
                weights_loaded=False,
                threshold_fitted=False,
            ),
        )
        for method in config["methods"]:
            runs = []
            for folder in sorted(p for p in (source / method).iterdir() if p.is_dir()):
                with np.load(folder / "scores.npz", allow_pickle=False) as data:
                    scores = data["scores"]
                if scores.shape != (len(ids), 6) or not np.isfinite(scores).all():
                    raise ValueError("Invalid six-way scores")
                predicted = scores.argmax(1)
                report = binary_metrics_from_six(labels, predicted)
                dest = stage / method / folder.name
                dest.mkdir(parents=True)
                write_json(dest / "metrics.json", report)
                with (dest / "predictions.tsv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream, delimiter="\t")
                    writer.writerow(["id", "six_prediction", "derived_prediction", "derived_truth"])
                    for i, pred, truth in zip(ids, predicted, labels, strict=True):
                        writer.writerow(
                            [i, int(pred), "Real" if pred == 0 else "Fake", "Real" if truth == 0 else "Fake"]
                        )
                runs.append(dict(run=folder.name, metrics=report))
            summary[method] = dict(
                runs=runs,
                **{
                    key: dict(
                        mean=np.mean([r["metrics"][key] for r in runs], axis=0).tolist(),
                        std=np.std([r["metrics"][key] for r in runs], axis=0, ddof=1).tolist()
                        if len(runs) > 1
                        else None,
                    )
                    for key in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]
                },
            )
        baseline = binary_metrics_from_six(labels, np.ones(len(labels), dtype=int))
        write_json(
            stage / "comparison.json",
            dict(
                methods=summary,
                always_fake_baseline=baseline,
                n=len(ids),
                test_opened=False,
                independent_test=False,
                note="Derived six-way decisions; not direct binary prompting or a trained binary head.",
            ),
        )
        with (stage / "summary.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(
                ["method", "n", "macro_f1", "accuracy", "balanced_accuracy", "recall_real", "recall_fake"]
            )
            for method, report in summary.items():
                writer.writerow(
                    [
                        method,
                        len(ids),
                        report["macro_f1"]["mean"],
                        report["accuracy"]["mean"],
                        report["balanced_accuracy"]["mean"],
                        *report["recall"]["mean"],
                    ]
                )
            writer.writerow(
                [
                    "always_fake",
                    len(ids),
                    baseline["macro_f1"],
                    baseline["accuracy"],
                    baseline["balanced_accuracy"],
                    *baseline["recall"],
                ]
            )
        seal_files(stage)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluate(args.source, args.output)
