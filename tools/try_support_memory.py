"""Paired residual support-memory experiment over verified train/dev caches."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.evaluation import metrics, select_support
from fakeddit_v3.memory import SupportMemory
from fakeddit_v3.models import load_head
from fakeddit_v3.workflow import feature_block


def execute(study, dataset, output):
    study = Path(study)
    verify_files(study)
    root = study / "few_evaluation"
    baseline = read_json(root / "comparison.json")
    if baseline["test_opened"] is not False:
        raise ValueError("Test must remain closed")
    train = feature_block(dataset, study / "train_cache", "train")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Incompatible or overlapping feature blocks")
    support = read_json(root / "support.json")
    truth = read_json(root / "dev_labels.json")
    if truth != dict(ids=dev["ids"], labels=dev["labels"].tolist()):
        raise ValueError("Baseline dev alignment mismatch")
    config = read_json(root / "config.json")
    rows = [
        dict(id=i, group_id=g, label=int(y), split="train")
        for i, g, y in zip(train["ids"], train["group_ids"], train["labels"], strict=True)
    ]
    for seed in config["seeds"]:
        if support[str(seed)] != select_support(rows, config["quota"], seed):
            raise ValueError("Support selector mismatch")
    index = {sample_id: i for i, sample_id in enumerate(train["ids"])}
    methods = ["memory_image", "memory_vt", "fixed_memory_image", "fixed_memory_vt"]
    plan = dict(
        version="paired-support-memory-v1",
        baseline=str(study),
        test_opened=False,
        cohort=train["cohort"],
        backbone=train["backbone"],
        seeds=config["seeds"],
        support_fingerprint=digest(support),
        train_cache=train["fingerprint"],
        dev_cache=dev["fingerprint"],
        betas=[1, 5],
        weights=[0.25, 0.5, 1],
        epsilon=1e-12,
        source={p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/memory.py")]},
        note="Posthoc exploratory dev. No claim of independent generalization.",
    )
    torch.set_num_threads(2)
    candidates = {m: {} for m in methods}
    arrays, control_runs = {}, []
    with exclusive_output(output) as stage:
        write_json(stage / "plan.json", plan)
        write_json(stage / "support.json", support)
        write_json(stage / "dev_labels.json", truth)
        for original in baseline["methods"]["fixed"]["runs"]:
            seed = original["seed"]
            indices = [index[i] for i in support[str(seed)]]
            memory = SupportMemory(
                train["v"][indices], train["t"][indices], train["labels"][indices], support[str(seed)]
            )
            head = load_head(root / original["artifact"])
            base = head.predict(dev["v"], dev["t"])["logits"]
            if metrics(dev["labels"], base.argmax(1)) != original["metrics"]:
                raise ValueError("Baseline replay mismatch")
            base_times = []
            for _ in range(5):
                start = time.perf_counter()
                head.predict(dev["v"], dev["t"])
                base_times.append(time.perf_counter() - start)
            control_runs.append(
                dict(seed=seed, metrics=original["metrics"], inference_seconds=float(np.median(base_times)))
            )
            arrays[f"fixed_{seed}"] = base
            for mode in ["image", "vt"]:
                for beta in plan["betas"]:
                    times = []
                    for _ in range(5):
                        start = time.perf_counter()
                        score = memory.scores(
                            dev["v"], dev["t"], beta=beta, modality=mode, query_ids=dev["ids"]
                        )
                        times.append(time.perf_counter() - start)
                    for residual in [False, True]:
                        method = ("fixed_" if residual else "") + "memory_" + mode
                        for weight in plan["weights"] if residual else [1]:
                            key = digest([method, beta, weight])[:12]
                            z = base + weight * score if residual else score
                            arrays[f"{key}_{seed}"] = z
                            candidate = candidates[method].setdefault(
                                key, dict(beta=beta, weight=weight, runs=[])
                            )
                            candidate["runs"].append(
                                dict(
                                    seed=seed,
                                    score_key=f"{key}_{seed}",
                                    metrics=metrics(dev["labels"], z.argmax(1)),
                                    inference_seconds=float(np.median(times))
                                    + (float(np.median(base_times)) if residual else 0),
                                )
                            )
            print(f"Support memory seed {seed} completed", flush=True)
        selected = {}
        for method, values in candidates.items():
            for candidate in values.values():
                f1 = [r["metrics"]["macro_f1"] for r in candidate["runs"]]
                candidate.update(mean=float(np.mean(f1)), std=float(np.std(f1, ddof=1)))
            best = max(values.values(), key=lambda r: (r["mean"], -r["weight"], -r["beta"]))
            delta = [
                a["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for a, b in zip(best["runs"], control_runs, strict=True)
            ]
            recall_delta = np.mean([r["metrics"]["recall"] for r in best["runs"]], 0) - np.mean(
                [r["metrics"]["recall"] for r in control_runs], 0
            )
            ratio = float(
                np.median([r["inference_seconds"] for r in best["runs"]])
                / np.median([r["inference_seconds"] for r in control_runs])
            )
            best.update(
                paired_deltas_vs_fixed=delta,
                recall_delta=recall_delta.tolist(),
                latency_ratio=ratio,
                eligible=bool(
                    np.mean(delta) >= 0.01
                    and sum(d > 0 for d in delta) >= 4
                    and all(recall_delta[c] >= -0.03 for c in [1, 2, 4])
                    and ratio <= 2
                ),
            )
            selected[method] = best
        np.savez_compressed(stage / "dev_scores.npz", **arrays)
        replayed = 0
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as stored:
            for values in candidates.values():
                for candidate in values.values():
                    for run in candidate["runs"]:
                        if metrics(dev["labels"], stored[run["score_key"]].argmax(1)) != run["metrics"]:
                            raise ValueError("Score replay mismatch")
                        replayed += 1
        write_json(stage / "candidates.json", candidates)
        write_json(
            stage / "comparison.json",
            dict(
                methods=selected,
                baseline=control_runs,
                test_opened=False,
                metric_runs_replayed=replayed,
                automatic_adoption=False,
            ),
        )
        seal_files(stage)
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    execute(args.study, args.dataset, args.output)
