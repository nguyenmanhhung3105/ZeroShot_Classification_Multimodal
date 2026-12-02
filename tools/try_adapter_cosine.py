"""Dev-only two-task adapter ablations on existing frozen feature caches."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.adapter_cosine import AdapterClassifier, fit_adapter, restore_adapter
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def summarize(records):
    summary = []
    for task, method, wd in sorted({(r["task"], r["method"], r["weight_decay"]) for r in records}):
        rows = [r for r in records if (r["task"], r["method"], r["weight_decay"]) == (task, method, wd)]
        row = dict(task=task, method=method, weight_decay=wd, seeds=[r["seed"] for r in rows])
        for metric in ["macro_f1", "accuracy", "balanced_accuracy"]:
            values = [r["metrics"][metric] for r in rows]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_std"] = float(np.std(values, ddof=1)) if len(rows) > 1 else None
        row.update(
            recall=np.mean([r["metrics"]["recall"] for r in rows], axis=0).tolist(),
            fit_seconds=sum(r["fit_seconds"] for r in rows),
            inference_seconds=sum(r["inference_seconds"] for r in rows),
        )
        summary.append(row)
    return summary


def compare(records, scores, labels, groups, cfg):
    """Paired group-bootstrap of mean seed F1 difference; exploratory, not a test claim."""
    comparisons = []
    for task in cfg["tasks"]:
        fn = binary_metrics if task == "2way" else metrics
        y = (labels > 0).astype(int) if task == "2way" else labels
        base = {r["seed"]: r for r in records if r["task"] == task and r["method"] == "baseline"}
        unique = sorted(set(groups))
        grouped = [np.flatnonzero(np.asarray(groups) == g) for g in unique]
        for method in cfg["modes"]:
            for wd in cfg["weight_decay"]:
                rows = [
                    r
                    for r in records
                    if r["task"] == task and r["method"] == method and r["weight_decay"] == wd
                ]
                gains = [r["metrics"]["macro_f1"] - base[r["seed"]]["metrics"]["macro_f1"] for r in rows]
                recall_delta = np.mean(
                    [np.asarray(r["metrics"]["recall"]) - base[r["seed"]]["metrics"]["recall"] for r in rows],
                    axis=0,
                )
                rng = np.random.default_rng(20261202)
                boot = []
                for _ in range(cfg["bootstrap_repeats"]):
                    ix = np.concatenate([grouped[i] for i in rng.integers(len(grouped), size=len(grouped))])
                    boot.append(
                        np.mean(
                            [
                                fn(y[ix], scores[r["key"]][ix].argmax(1))["macro_f1"]
                                - fn(y[ix], scores[base[r["seed"]]["key"]][ix].argmax(1))["macro_f1"]
                                for r in rows
                            ]
                        )
                    )
                rule = cfg["promotion"]
                passed = (
                    np.mean(gains) >= rule["minimum_mean_gain"]
                    and sum(g > 0 for g in gains) >= rule["required_seed_wins"]
                    and recall_delta.min() >= -rule["maximum_recall_drop"]
                )
                comparisons.append(
                    dict(
                        task=task,
                        method=method,
                        weight_decay=wd,
                        seed_gains=gains,
                        mean_gain=float(np.mean(gains)),
                        seed_wins=sum(g > 0 for g in gains),
                        recall_delta=recall_delta.tolist(),
                        paired_group_bootstrap_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                        screen_pass=bool(passed),
                        promoted=False,
                    )
                )
    return comparisons


def execute(config_path, output):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if (
        cfg["test_enabled"] is not False
        or cfg["tasks"] != ["2way", "6way"]
        or cfg["seeds"] != ref["seeds"]
        or cfg["quota"] != ref["quota"]
        or set(cfg["modes"]) != AdapterClassifier.MODES
        or len(cfg["modes"]) != 4
        or cfg["bootstrap_repeats"] < 1
    ):
        raise ValueError("Locked support/two-task/dev-only protocol required")
    source, study = Path(cfg["base_source"]), Path(ref["study"])
    verify_files(source)
    oldplan = read_json(source / "plan.json")
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or dev["cohort"] != ref["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
        or oldplan["train_fingerprint"] != train["fingerprint"]
        or oldplan["dev_fingerprint"] != dev["fingerprint"]
        or oldplan["dev_ids"] != dev["ids"]
    ):
        raise ValueError("Cache/source fingerprint or split identity mismatch")
    prototypes = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    if digest(prototypes["metadata"]["identity"]["encoder"]) != train["backbone"]:
        raise ValueError("Prototype and query encoder mismatch")
    anchors = [unit(prototypes[k].mean(1)) for k in ["image", "title"]]
    lookup = {key: i for i, key in enumerate(train["ids"])}
    records, scores, swapped, branches, training = [], {}, {}, {}, {}
    permutation = derangement(dev["group_ids"], 101)
    with exclusive_output(output) as out:
        (out / "models").mkdir()
        (out / "base").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                reference=ref,
                cohort=dev["cohort"],
                support=oldplan["support"],
                dev_ids=dev["ids"],
                dev_groups=dev["group_ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                backbone=dev["backbone"],
                prototype_fingerprint=prototypes["metadata"]["fingerprint"],
                test_opened=False,
                torch_version=torch.__version__,
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path(config_path),
                        Path("src/fakeddit_v3/adapter_cosine.py"),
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
        np.savez_compressed(out / "permutation.npz", title_indices=permutation)
        for task in cfg["tasks"]:
            ai, at = anchors if task == "6way" else [group_anchors(a) for a in anchors]
            fn = metrics if task == "6way" else binary_metrics
            truth = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            for seed in cfg["seeds"]:
                name = f"{task}_{seed}"
                ids = oldplan["support"][task][str(seed)]
                if len(set(ids)) != len(ids):
                    raise ValueError("Duplicate support ID")
                ix = [lookup[key] for key in ids]
                y = train["labels"][ix] if task == "6way" else (train["labels"][ix] > 0).astype(int)
                if not np.array_equal(np.bincount(y, minlength=len(ai)), np.full(len(ai), cfg["quota"])):
                    raise ValueError("Support quota changed")
                with np.load(source / "base" / f"{name}.npz", allow_pickle=False) as data:
                    base = {k: data[k] for k in data.files}
                np.savez_compressed(out / "base" / f"{name}.npz", **base)
                start = time.perf_counter()
                z = predict_affine(base, probe_features(dev["v"], dev["t"], "vtr_raw"))
                elapsed = time.perf_counter() - start
                with np.load(source / "scores.npz", allow_pickle=False) as data:
                    np.testing.assert_allclose(z, data[f"baseline_{name}"], atol=5e-4)
                    np.testing.assert_array_equal(z.argmax(1), data[f"baseline_{name}"].argmax(1))
                key = f"baseline_{name}"
                scores[key] = z
                records.append(
                    dict(
                        key=key,
                        task=task,
                        seed=seed,
                        method="baseline",
                        weight_decay=-1.0,
                        metrics=fn(truth, z.argmax(1)),
                        fit_seconds=0.0,
                        inference_seconds=elapsed,
                        fit_timing_note="replayed historical fit, not retrained",
                        evidence_status="not_computed",
                        calibration_status="not_fitted",
                    )
                )
                for wd in cfg["weight_decay"]:
                    for mode in cfg["modes"]:
                        key = f"{mode}_{name}_wd{wd}"
                        # Enforce capacity before fit, not after spending the budget.
                        with torch.random.fork_rng():
                            candidate = AdapterClassifier(
                                train["v"].shape[1], len(ai), cfg["rank"], mode, cfg["scale"]
                            )
                            if sum(p.numel() for p in candidate.parameters()) > cfg["maximum_parameters"]:
                                raise ValueError("Parameter budget exceeded")
                        start = time.perf_counter()
                        model, audit = fit_adapter(
                            train["v"][ix],
                            train["t"][ix],
                            y,
                            ai,
                            at,
                            seed,
                            mode=mode,
                            rank=cfg["rank"],
                            epochs=cfg["epochs"],
                            lr=cfg["lr"],
                            weight_decay=wd,
                            scale=cfg["scale"],
                        )
                        fit = time.perf_counter() - start
                        state = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
                        np.savez_compressed(out / "models" / f"{key}.npz", **state)
                        with np.load(out / "models" / f"{key}.npz", allow_pickle=False) as data:
                            restored = restore_adapter(audit["spec"], data)
                        start = time.perf_counter()
                        result = model.predict(dev["v"], dev["t"])
                        infer = time.perf_counter() - start
                        np.testing.assert_array_equal(
                            restored.predict(dev["v"], dev["t"])["logits"], result["logits"]
                        )
                        np.testing.assert_allclose(
                            result["contributions"].sum(1), result["logits"], atol=1e-6
                        )
                        scores[key], branches[key] = result["logits"], result["contributions"]
                        swapped[key] = restored.predict(dev["v"], dev["t"][permutation])["logits"]
                        training[key] = dict(**audit, support_ids=ids)
                        records.append(
                            dict(
                                key=key,
                                task=task,
                                seed=seed,
                                method=mode,
                                weight_decay=wd,
                                metrics=fn(truth, result["logits"].argmax(1)),
                                fit_seconds=fit,
                                inference_seconds=infer,
                                evidence_status="not_computed",
                                calibration_status="not_fitted",
                            )
                        )
                print("Completed adapter trial", task, seed, flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "branches.npz", **branches)
        np.savez_compressed(out / "swapped_scores.npz", **swapped)
        write_json(out / "training.json", training)
        write_json(out / "runs.json", records)
        summary = summarize(records)
        write_json(out / "summary.json", summary)
        write_json(out / "comparison.json", compare(records, scores, dev["labels"], dev["group_ids"], cfg))
        write_json(
            out / "verification.json",
            dict(
                head_replays=len(training),
                branch_sums=len(training),
                test_opened=False,
                zero_new_encodings=True,
                promoted=False,
                artifact_bytes_before_checksums=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
            ),
        )
        seal_files(out)
    return summary


def review(output):
    output = Path(output)
    verify_files(output)
    plan, records = read_json(output / "plan.json"), read_json(output / "runs.json")
    ref = plan["reference"]
    dev = feature_block(ref["dataset"], Path(ref["study"]) / "dev_cache", "dev", role="dev_model")
    if (
        dev["ids"] != plan["dev_ids"]
        or dev["fingerprint"] != plan["dev_fingerprint"]
        or dev["cohort"] != plan["cohort"]
        or dev["backbone"] != plan["backbone"]
    ):
        raise ValueError("Query identity changed")
    truth = read_json(output / "truth.json")
    training = read_json(output / "training.json")
    with np.load(output / "permutation.npz", allow_pickle=False) as data:
        ix = data["title_indices"]
    np.testing.assert_array_equal(np.sort(ix), np.arange(len(dev["ids"])))
    if any(dev["group_ids"][i] == dev["group_ids"][j] for i, j in enumerate(ix)):
        raise ValueError("Invalid diagnostic group permutation")
    with (
        np.load(output / "scores.npz", allow_pickle=False) as scores,
        np.load(output / "branches.npz", allow_pickle=False) as branches,
        np.load(output / "swapped_scores.npz", allow_pickle=False) as swapped,
    ):
        for row in records:
            key, task = row["key"], row["task"]
            y = np.asarray(truth["labels_" + task])
            np.testing.assert_array_equal(
                y, dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            )
            fn = metrics if task == "6way" else binary_metrics
            if fn(y, scores[key].argmax(1)) != row["metrics"]:
                raise ValueError("Metric replay mismatch")
            if row["method"] == "baseline":
                with np.load(output / "base" / f"{task}_{row['seed']}.npz", allow_pickle=False) as data:
                    z = predict_affine(dict(data), probe_features(dev["v"], dev["t"], "vtr_raw"))
                np.testing.assert_allclose(z, scores[key], atol=1e-8)
                continue
            with np.load(output / "models" / f"{key}.npz", allow_pickle=False) as data:
                model = restore_adapter(training[key]["spec"], data)
            result = model.predict(dev["v"], dev["t"])
            np.testing.assert_array_equal(result["logits"], scores[key])
            np.testing.assert_array_equal(result["contributions"], branches[key])
            np.testing.assert_allclose(branches[key].sum(1), scores[key], atol=1e-6)
            np.testing.assert_array_equal(model.predict(dev["v"], dev["t"][ix])["logits"], swapped[key])
        # Recompute uncertainty and screening too; no refitting or test access.
        if compare(records, scores, dev["labels"], dev["group_ids"], plan["config"]) != read_json(
            output / "comparison.json"
        ):
            raise ValueError("Comparison replay mismatch")
    if summarize(records) != read_json(output / "summary.json"):
        raise ValueError("Summary replay mismatch")
    return dict(
        status="pass",
        metric_replays=len(records),
        head_replays=len(training),
        swapped_replays=len(training),
        test_opened=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/adapter_cosine_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        print(review(args.output) if args.review else execute(args.config, args.output))
