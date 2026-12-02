"""Evaluate positive OOF-consistency weights with a class-wise shuffled control."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.consistency import consistency_weights, fit_consistent, oof_predictions
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(config_path, output):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"] or cfg["folds"] != 4:
        raise ValueError("Locked dev-only consistency trial required")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    anchors = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    lookup = {k: i for i, k in enumerate(train["ids"])}
    records, scores, comparison = [], {}, {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        (out / "oof").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_encodings=0,
                additional_labels=0,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                labels_6way=dev["labels"].tolist(),
                labels_2way=binary_labels(dev["labels"]).tolist(),
                ids=dev["ids"],
            ),
        )
        for task in ["2way", "6way"]:
            source = Path(cfg["two_source"] if task == "2way" else cfg["six_source"])
            verify_files(source)
            if task == "2way":
                identity = read_json(source / "identity.json")
                support = identity["task2_support"]
                choice = read_json(source / "comparison.json")["task2"]["selected"]
                old = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in choice["keys"]}
                ids = identity["query_ids"]
            else:
                identity = read_json(source / "frozen_candidate.json")
                support = identity["support"]
                ids = read_json(source / "query_ids.json")["dev_model"]
            if identity["cohort"] != dev["cohort"] or ids != dev["ids"] or train["cohort"] != dev["cohort"]:
                raise ValueError("Frozen task identity mismatch")
            truth = binary_labels(dev["labels"]) if task == "2way" else dev["labels"]
            metric = binary_metrics if task == "2way" else metrics
            image, title = [group_anchors(a) for a in anchors] if task == "2way" else anchors
            baseline = {}
            for seed in cfg["seeds"]:
                support_ids = support[str(seed)]
                ix = [lookup[k] for k in support_ids]
                v, t = train["v"][ix], train["t"][ix]
                y = binary_labels(train["labels"][ix]) if task == "2way" else train["labels"][ix]
                folds = np.empty(len(ix), dtype=int)
                for label in np.unique(y):
                    ordered = sorted(
                        np.flatnonzero(y == label),
                        key=lambda i: digest(["support-oof-v1", seed, support_ids[i]]),
                    )
                    folds[ordered] = np.arange(len(ordered)) % cfg["folds"]
                c = cfg["teacher_C_by_task"][task]
                teacher = oof_predictions(v, t, y, folds, image, title, c)
                base = fit_consistent(v, t, y, c, image, title, None)
                z = predict_affine(base, q)
                with np.load(source / "scores.npz", allow_pickle=False) as saved:
                    expected = saved[old[seed]["key"]] if task == "2way" else saved[f"dev_model_{seed}"]
                    np.testing.assert_allclose(z, expected, atol=5e-4)
                    np.testing.assert_array_equal(z.argmax(1), expected.argmax(1))
                baseline[seed] = metric(truth, z.argmax(1))
                scores[f"{task}_baseline_seed{seed}"] = z
                np.savez_compressed(out / "oof" / f"{task}_seed{seed}.npz", logits=teacher, folds=folds)
                write_json(
                    out / "oof" / f"{task}_seed{seed}.json",
                    dict(ids=support_ids, labels=y.tolist(), folds=folds.tolist()),
                )
                for mode in cfg["controls"]:
                    for floor in cfg["floor"]:
                        w = consistency_weights(
                            teacher,
                            y,
                            floor,
                            shuffle_seed=cfg["shuffle_seed"] if mode == "within_class_shuffled" else None,
                        )
                        for c in cfg["C_by_task"][task]:
                            start = time.perf_counter()
                            model = fit_consistent(v, t, y, c, image, title, w)
                            seconds = time.perf_counter() - start
                            key = f"{task}_{mode}_floor{floor}_C{c}_seed{seed}"
                            z = predict_affine(model, q)
                            scores[key] = z
                            np.savez_compressed(out / "heads" / (key + ".npz"), **model)
                            records.append(
                                dict(
                                    key=key,
                                    task=task,
                                    mode=mode,
                                    floor=floor,
                                    C=c,
                                    seed=seed,
                                    metrics=metric(truth, z.argmax(1)),
                                    fit_seconds=seconds,
                                    minimum_weight=float(w.min()),
                                    effective_sample_size=float(w.sum() ** 2 / np.sum(w**2)),
                                    all_support_retained=True,
                                )
                            )
                print("Consistency trial complete", task, seed, flush=True)
            summaries = []
            for mode in cfg["controls"]:
                for floor in cfg["floor"]:
                    for c in cfg["C_by_task"][task]:
                        group = [
                            r
                            for r in records
                            if (r["task"], r["mode"], r["floor"], r["C"]) == (task, mode, floor, c)
                        ]
                        values = [r["metrics"]["macro_f1"] for r in group]
                        delta = [r["metrics"]["macro_f1"] - baseline[r["seed"]]["macro_f1"] for r in group]
                        drop = np.mean([baseline[r["seed"]]["recall"] for r in group], 0) - np.mean(
                            [r["metrics"]["recall"] for r in group], 0
                        )
                        summaries.append(
                            dict(
                                mode=mode,
                                floor=floor,
                                C=c,
                                mean=float(np.mean(values)),
                                std=float(np.std(values, ddof=1)),
                                seed_deltas=delta,
                                recall_drop=drop.tolist(),
                                keys=[r["key"] for r in group],
                                dev_screen_passed=bool(
                                    mode == "consistent"
                                    and np.mean(delta) >= 0.01
                                    and all(d > 0 for d in delta)
                                    and drop.max() <= 0.03
                                ),
                            )
                        )
            eligible = [r for r in summaries if r["dev_screen_passed"]]
            comparison[task] = dict(
                all_configurations=summaries,
                best_mean=max(summaries, key=lambda r: r["mean"]),
                admissible=max(eligible, key=lambda r: r["mean"]) if eligible else None,
            )
        write_json(out / "runs.json", records)
        write_json(
            out / "comparison.json", dict(tasks=comparison, test_opened=False, independent_superiority=False)
        )
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
        print({task: data["best_mean"] for task, data in comparison.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/support_consistency_v1.json")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        execute(a.config, a.output)
