"""Paired, support-only gate-collapse diagnostics using existing frozen caches."""

import argparse
import itertools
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
from fakeddit_v3.models import EXPERIMENTAL_METHODS, fit_head
from fakeddit_v3.workflow import feature_block


def execute(study, dataset, output):
    study = Path(study)
    verify_files(study)
    baseline_root = study / "few_evaluation"
    baseline = read_json(baseline_root / "comparison.json")
    config = read_json(baseline_root / "config.json")
    if baseline["test_opened"] is not False or config.get("synthetic"):
        raise ValueError("Real development comparison with test closed required")
    train = feature_block(dataset, study / "train_cache", "train")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    if train["backbone"] != dev["backbone"] or train["cohort"] != dev["cohort"]:
        raise ValueError("Cache identity mismatch")
    if set(train["group_ids"]) & set(dev["group_ids"]):
        raise ValueError("Support/dev groups overlap")
    truth = read_json(baseline_root / "dev_labels.json")
    if truth["ids"] != dev["ids"] or truth["labels"] != dev["labels"].tolist():
        raise ValueError("Baseline evaluation alignment mismatch")
    support = read_json(baseline_root / "support.json")
    rows = [
        dict(id=i, group_id=g, label=int(y), split="train")
        for i, g, y in zip(train["ids"], train["group_ids"], train["labels"], strict=True)
    ]
    for seed in config["seeds"]:
        if support[str(seed)] != select_support(rows, config["quota"], seed):
            raise ValueError("Baseline support differs from locked selector")
    index = {sample_id: i for i, sample_id in enumerate(train["ids"])}
    grid = list(itertools.product(config["learning_rates"], config["weight_decays"]))
    plan = dict(
        version="gate-collapse-repair-v1",
        baseline=str(study),
        test_opened=False,
        methods=list(EXPERIMENTAL_METHODS),
        config=config,
        auxiliary_weight=0.3,
        uniform_kl_weight=0.1,
        seeds=config["seeds"],
        fit_count=len(grid) * len(config["seeds"]) * 3,
        support_fingerprint=digest(support),
        train_cache=train["fingerprint"],
        dev_cache=dev["fingerprint"],
        cohort=train["cohort"],
        backbone=train["backbone"],
        source={p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/models.py")]},
        note="Prospective combined intervention; exploratory reused dev, no test claim.",
    )
    torch.set_num_threads(2)
    scores, weights, chosen = {}, {}, {}
    with exclusive_output(output) as stage:
        write_json(stage / "plan.json", plan)
        write_json(stage / "support.json", support)
        write_json(stage / "dev_labels.json", truth)
        for method in EXPERIMENTAL_METHODS:
            candidates, states = [], {}
            for lr, wd in grid:
                key = digest([method, lr, wd])[:12]
                runs = []
                for seed in config["seeds"]:
                    indices = [index[i] for i in support[str(seed)]]
                    start = time.perf_counter()
                    model = fit_head(
                        train["v"][indices],
                        train["t"][indices],
                        train["labels"][indices],
                        method,
                        seed,
                        epochs=config["epochs"],
                        batch_size=config["batch_size"],
                        lr=lr,
                        weight_decay=wd,
                    )
                    training = time.perf_counter() - start
                    start = time.perf_counter()
                    pred = model.predict(dev["v"], dev["t"])
                    inference = time.perf_counter() - start
                    score_key = f"{key}_seed{seed}"
                    scores[score_key] = pred["logits"]
                    scores[score_key + "_alpha"] = pred["alpha"]
                    result = metrics(dev["labels"], pred["logits"].argmax(1))
                    runs.append(
                        dict(
                            seed=seed,
                            metrics=result,
                            score_key=score_key,
                            training_seconds=training,
                            inference_seconds=inference,
                            alpha_mean=pred["alpha"].mean(0).tolist(),
                            alpha_winners=np.bincount(pred["alpha"].argmax(1), minlength=3).tolist(),
                        )
                    )
                    states[score_key] = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
                    print(f"{method} lr={lr} wd={wd} seed={seed} F1={result['macro_f1']:.4f}", flush=True)
                f1 = [r["metrics"]["macro_f1"] for r in runs]
                candidates.append(
                    dict(
                        lr=lr,
                        weight_decay=wd,
                        runs=runs,
                        mean=float(np.mean(f1)),
                        std=float(np.std(f1, ddof=1)),
                    )
                )
            selected = max(candidates, key=lambda r: (r["mean"], r["weight_decay"], -r["lr"]))
            selected["paired_deltas_vs_fixed"] = [
                a["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for a, b in zip(selected["runs"], baseline["methods"]["fixed"]["runs"], strict=True)
            ]
            chosen[method] = selected
            for run in selected["runs"]:
                for name, value in states[run["score_key"]].items():
                    weights[run["score_key"] + "/" + name] = value
            write_json(stage / f"{method}_candidates.json", candidates)
        np.savez_compressed(stage / "dev_scores.npz", **scores)
        np.savez_compressed(stage / "selected_weights.npz", **weights)
        # Replay every trial, not just the chosen configuration.
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as stored:
            for method in EXPERIMENTAL_METHODS:
                for candidate in read_json(stage / f"{method}_candidates.json"):
                    for run in candidate["runs"]:
                        replay = metrics(dev["labels"], stored[run["score_key"]].argmax(1))
                        if replay != run["metrics"]:
                            raise ValueError("Saved logits metric replay mismatch")
        write_json(
            stage / "comparison.json",
            dict(
                methods=chosen,
                baseline=baseline["methods"],
                test_opened=False,
                metric_runs_replayed=plan["fit_count"],
                automatic_adoption=False,
            ),
        )
        seal_files(stage)
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    execute(args.study, args.dataset, args.output)
