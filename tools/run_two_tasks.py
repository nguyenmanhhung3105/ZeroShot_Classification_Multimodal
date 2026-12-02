"""Independent two-way evaluation and six-way references, using locked train/dev features only."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import (
    METHODS,
    binary_labels,
    binary_metrics,
    fit_binary,
    group_anchors,
    predict_binary,
    select_binary_support,
)
from fakeddit_v3.common import (
    SEEDS,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import binary_metrics_from_six
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(config_path, output, results, prepare_only=True):
    config = read_json(config_path)
    if (
        config["tasks"] != ["2way", "6way"]
        or config["test_enabled"] is not False
        or config["query_role"] != "dev_model"
        or config["seeds"] != SEEDS
        or config["two_way_total_support"] != 2 * config["two_way_support_per_class"]
        or config["six_way_total_support"] != 6 * config["six_way_support_per_class"]
        or config["two_way_methods"] != METHODS
    ):
        raise ValueError("Explicit independent two/six-way dev-only protocol required")
    reference = read_json(config["reference_config"])
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=config,
                config_sha256=file_hash(config_path),
                test_opened=False,
                code_sha256=file_hash(Path(__file__)),
                prepare_only=prepare_only,
            ),
        )
        if prepare_only:
            seal_files(out)
            print("Prepared independent task protocol; no data/model access:", output)
            return
        study = Path(reference["study"])
        train = feature_block(reference["dataset"], study / "train_cache", "train")
        dev = feature_block(reference["dataset"], study / "dev_cache", "dev", role="dev_model")
        if (
            train["cohort"] != dev["cohort"]
            or train["backbone"] != dev["backbone"]
            or set(train["ids"]) & set(dev["ids"])
            or set(train["group_ids"]) & set(dev["group_ids"])
        ):
            raise ValueError("Task cohort/backbone/group overlap mismatch")
        rows = [
            dict(id=k, group_id=g, label=int(y), split="train")
            for k, g, y in zip(train["ids"], train["group_ids"], train["labels"], strict=True)
        ]
        lookup = {k: i for i, k in enumerate(train["ids"])}
        support = {str(s): select_binary_support(rows, config["two_way_support_per_class"], s) for s in SEEDS}
        p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
        image, title = [group_anchors(unit(p[k].mean(1))) for k in ["image", "title"]]
        labels = binary_labels(dev["labels"])
        write_json(
            out / "identity.json",
            dict(
                cohort=train["cohort"],
                backbone=train["backbone"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                task2_label_order=["Real", "Fake"],
                task2_support=support,
                query_ids=dev["ids"],
                test_opened=False,
                additional_encoder_calls=0,
                task2_budget=config["two_way_total_support"],
                task6_budget=config["six_way_total_support"],
                task2_support_is_not_six_way_support=True,
            ),
        )
        write_json(
            out / "truth.json",
            dict(ids=dev["ids"], labels_2way=labels.tolist(), labels_6way=dev["labels"].tolist()),
        )
        (out / "heads").mkdir()
        zero = {}
        zs = {
            "grouped_image_prototype": dev["v"] @ image.T,
            "grouped_title_prototype": dev["t"] @ title.T,
            "grouped_weighted_vt": 0.75 * (dev["v"] @ image.T) + 0.25 * (dev["t"] @ title.T),
        }
        for method, z in zs.items():
            zero[method] = binary_metrics(labels, z.argmax(1))
        np.savez_compressed(out / "zero_scores.npz", **zs)
        write_json(out / "zero_metrics.json", zero)
        runs, scores = [], {}
        for method in config["two_way_methods"]:
            for c in config["C"]:
                for seed in SEEDS:
                    ix = [lookup[k] for k in support[str(seed)]]
                    started = time.perf_counter()
                    model = fit_binary(
                        train["v"][ix],
                        train["t"][ix],
                        binary_labels(train["labels"][ix]),
                        method,
                        c,
                        image,
                        title,
                    )
                    fit_seconds = time.perf_counter() - started
                    started = time.perf_counter()
                    z = predict_binary(model, dev["v"], dev["t"])["logits"]
                    elapsed = time.perf_counter() - started
                    key = f"{method}_C{c}_seed{seed}"
                    np.savez_compressed(out / "heads" / (key + ".npz"), **model)
                    with np.load(out / "heads" / (key + ".npz"), allow_pickle=False) as loaded:
                        replay = predict_binary(loaded, dev["v"], dev["t"])["logits"]
                        np.testing.assert_allclose(replay, z, atol=1e-10)
                        # Evaluation labels affect metrics only, never the scores.
                        binary_metrics(labels[::-1], replay.argmax(1))
                        np.testing.assert_array_equal(predict_binary(loaded, dev["v"], dev["t"])["logits"], z)
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            method=method,
                            C=c,
                            seed=seed,
                            metrics=binary_metrics(labels, z.argmax(1)),
                            fit_seconds=fit_seconds,
                            inference_seconds=elapsed,
                            artifact_bytes=(out / "heads" / (key + ".npz")).stat().st_size,
                        )
                    )
        summary = []
        for method in config["two_way_methods"]:
            for c in config["C"]:
                group = [r for r in runs if r["method"] == method and r["C"] == c]
                values = [r["metrics"]["macro_f1"] for r in group]
                summary.append(
                    dict(
                        method=method,
                        C=c,
                        macro_f1_mean=float(np.mean(values)),
                        macro_f1_std=float(np.std(values, ddof=1)),
                        accuracy_mean=float(np.mean([r["metrics"]["accuracy"] for r in group])),
                        balanced_accuracy_mean=float(
                            np.mean([r["metrics"]["balanced_accuracy"] for r in group])
                        ),
                        recall_mean=np.mean([r["metrics"]["recall"] for r in group], axis=0).tolist(),
                        keys=[r["key"] for r in group],
                    )
                )
        best_by_method = {
            method: max(
                [r for r in summary if r["method"] == method], key=lambda r: (r["macro_f1_mean"], -r["C"])
            )
            for method in METHODS
        }
        best = max(best_by_method.values(), key=lambda r: r["macro_f1_mean"])
        # The six-way model remains independently fitted/selected, never routed through the binary head.
        six = Path(config["six_way_candidate"])
        verify_files(six)
        frozen = read_json(six / "frozen_candidate.json")
        if (
            frozen["cohort"] != train["cohort"]
            or frozen["backbone"] != train["backbone"]
            or frozen["test_opened"] is not False
        ):
            raise ValueError("Six-way reference identity mismatch")
        if (
            read_json(six / "query_ids.json")["dev_model"] != dev["ids"]
            or frozen["fit_labels_per_seed"] != config["six_way_total_support"]
        ):
            raise ValueError("Six-way query order or support budget mismatch")
        six_review = read_json(six / "review.json")
        with np.load(six / "scores.npz", allow_pickle=False) as ss:
            derived = {
                str(s): binary_metrics_from_six(dev["labels"], ss[f"dev_model_{s}"].argmax(1)) for s in SEEDS
            }
        for r in runs:
            np.testing.assert_allclose(
                binary_metrics(labels, scores[r["key"]].argmax(1))["macro_f1"],
                r["metrics"]["macro_f1"],
                atol=1e-12,
            )
        report = dict(
            version=config["version"],
            task2=dict(
                best_by_method=best_by_method,
                selected=best,
                zero_shot=zero,
                support_per_binary_class=config["two_way_support_per_class"],
                total_support=config["two_way_total_support"],
                label_order=["Real", "Fake"],
                confidence_status="not_calibrated_for_new_task",
                evidence_status="not_computed",
            ),
            task6=dict(
                source=str(six),
                macro_f1_mean=frozen["selection"]["mean"],
                macro_f1_std=frozen["selection"]["std"],
                support_per_six_way_class=config["six_way_support_per_class"],
                total_support=config["six_way_total_support"],
            ),
            derived_binary_from_six_way=dict(
                runs=derived,
                independent_task2=False,
                macro_f1_mean=float(np.mean([r["macro_f1"] for r in derived.values()])),
            ),
            task2_query_distribution=np.bincount(labels, minlength=2).tolist(),
            test_opened=False,
            independent_superiority=False,
            note="2way and6way differ in task and total label budget; no cross-task ranking. Binary six-way collapse is only a reference. Same dev was used adaptively before this protocol.",
            six_way_serving_verified=all(r["serving_predictions_match"] for r in six_review["runs"].values()),
        )
        write_json(out / "runs.json", runs)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "comparison.json", dict(all_configurations=summary, **report))
        seal_files(out)
    with exclusive_output(results) as out:
        write_json(out / "summary.json", report)
        with (out / "comparison_2way.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "method",
                    "C",
                    "macro_f1_mean",
                    "macro_f1_std",
                    "accuracy_mean",
                    "balanced_accuracy_mean",
                    "recall_mean",
                    "keys",
                ],
            )
            writer.writeheader()
            writer.writerows(summary)
        seal_files(out)
    print("Two-way selected:", best, "Six-way reference unchanged:", report["task6"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/two_tasks_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--results", default="results/method_comparison/two_tasks/metaclip2_worldwide/dev_n1497/two_tasks_v1"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Fit small heads from existing frozen features; default prepare-only",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output, args.results, prepare_only=not args.execute)
