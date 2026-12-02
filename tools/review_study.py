"""Offline metric replay and compact comparison for a sealed dev study."""

import argparse
import csv
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics


def review(source, output):
    source = Path(source)
    verify_files(source)
    comparison = read_json(source / "comparison.json")
    if comparison.get("test_opened") is not False:
        raise ValueError("Only test-closed development comparisons supported")
    few = (source / "support.json").exists()
    truth = read_json(source / ("dev_labels.json" if few else "labels.json"))
    ids = truth["ids"] if few else read_json(source / "ids.json")
    labels = truth["labels"] if few else truth
    support = read_json(source / "support.json") if few else None
    rows, checked = [], 0
    for method, result in comparison["methods"].items():
        for run in result["runs"]:
            path = (
                source / run["artifact"]
                if few
                else source / method / ("fixed" if run["seed"] is None else f"seed_{run['seed']}")
            )
            verify_files(path)
            if few:
                if read_json(path / "dev_ids.json") != ids:
                    raise ValueError("Evaluation ID/order mismatch")
                spec = read_json(path / "model.json")["metadata"]
                if spec["support_ids"] != support[str(run["seed"])]:
                    raise ValueError("Support mismatch between methods")
            with np.load(path / ("dev_logits.npz" if few else "scores.npz"), allow_pickle=False) as data:
                scores = data["logits" if few else "scores"]
                replay = metrics(labels, scores.argmax(1))
            for key in replay:
                if not np.allclose(replay[key], run["metrics"][key], atol=1e-12, rtol=0):
                    raise ValueError(f"Metric replay mismatch: {method}/{key}")
            checked += 1
        f1 = [r["metrics"]["macro_f1"] for r in result["runs"]]
        mean = float(np.mean(f1))
        if not np.isclose(mean, result["mean" if few else "macro_f1_mean"], atol=1e-12, rtol=0):
            raise ValueError("Aggregate mismatch")
        rows.append(
            dict(
                method=method,
                regime="few_shot" if few else "zero_shot",
                n=len(ids),
                macro_f1_mean=mean,
                macro_f1_std=float(np.std(f1, ddof=1)) if len(f1) > 1 else None,
                accuracy_mean=float(np.mean([r["metrics"]["accuracy"] for r in result["runs"]])),
                balanced_accuracy_mean=float(
                    np.mean([r["metrics"]["balanced_accuracy"] for r in result["runs"]])
                ),
                recall_mean=np.mean([r["metrics"]["recall"] for r in result["runs"]], axis=0).tolist(),
            )
        )
    with exclusive_output(output) as stage:
        write_json(
            stage / "review.json",
            dict(
                source=str(source),
                metric_runs_verified=checked,
                methods=rows,
                test_opened=False,
                interpretation="exploratory_dev_not_independent_validation",
                selected_method=comparison.get("selected_method"),
            ),
        )
        with (stage / "comparison.tsv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["macro_f1_mean"], reverse=True))
        seal_files(stage)
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("Metric runs verified:", review(args.source, args.output))
