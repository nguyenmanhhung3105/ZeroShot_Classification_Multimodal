"""Separate zero-shot prompt geometry and support-only feature-scaling experiments."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.adaptation import METHODS, AdaptedHead, fit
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
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import (
    REPRESENTATION_METHODS,
    load_prototypes,
    predict,
    predict_neutral,
    predict_representation,
)


def zero(study, dataset, output):
    block = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    bank = read_json(study / "bank.json")
    proto = load_prototypes(study / "prototypes", bank)
    meta = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if proto["metadata"]["identity"]["encoder"][key] != meta[key]:
            raise ValueError("Prototype/query backbone identity mismatch")
    methods = ["prototype_image", "prototype_title", "prototype_vt", *REPRESENTATION_METHODS]
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                version="prompt-geometry-v1",
                methods=methods,
                cohort=block["cohort"],
                cache=block["fingerprint"],
                test_opened=False,
                bank=proto["metadata"]["fingerprint"],
                fitted_with_support=False,
                query_labels_used_for_prediction=False,
                new_prompt_encoding=False,
                source=file_hash(Path("src/fakeddit_v3/zeroshot.py")),
                note="Fixed finite prompt-only controls, reused exploratory dev, no independent test claim",
            ),
        )
        scores, results = {}, {}
        for method in methods:
            start = time.perf_counter()
            function = predict if method.startswith("prototype_") else predict_representation
            pred = function(block["v"], block["t"], proto, method)
            results[method] = dict(
                metrics=metrics(block["labels"], pred["scores"].argmax(1)),
                inference_seconds=time.perf_counter() - start,
            )
            scores[method] = pred["scores"]
            print(f"ZERO {method} F1={results[method]['metrics']['macro_f1']:.6f}", flush=True)
        np.savez_compressed(stage / "dev_scores.npz", **scores)
        write_json(stage / "dev_labels.json", dict(ids=block["ids"], labels=block["labels"].tolist()))
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as saved:
            for method, result in results.items():
                if metrics(block["labels"], saved[method].argmax(1)) != result["metrics"]:
                    raise ValueError("Zero-shot replay mismatch")
        write_json(
            stage / "comparison.json",
            dict(methods=results, test_opened=False, metric_runs_replayed=len(results)),
        )
        seal_files(stage)


def few(study, dataset, output):
    root = study / "few_evaluation"
    baseline, config = read_json(root / "comparison.json"), read_json(root / "config.json")
    if baseline["test_opened"] is not False or config["synthetic"]:
        raise ValueError("Real dev-only baseline required")
    train = feature_block(dataset, study / "train_cache", "train")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or train["cohort"] != baseline["cohort"]
        or train["backbone"] != dev["backbone"]
        or train["backbone"] != baseline["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Experiment identity/group mismatch")
    truth = read_json(root / "dev_labels.json")
    if truth != dict(ids=dev["ids"], labels=dev["labels"].tolist()):
        raise ValueError("Evaluation identity mismatch")
    support = read_json(root / "support.json")
    rows = [
        dict(id=i, group_id=g, label=int(y), split="train")
        for i, g, y in zip(train["ids"], train["group_ids"], train["labels"], strict=True)
    ]
    for seed in config["seeds"]:
        if support[str(seed)] != select_support(rows, config["quota"], seed):
            raise ValueError("Support changed")
    index = {sample_id: i for i, sample_id in enumerate(train["ids"])}
    grid = list(itertools.product(config["learning_rates"], config["weight_decays"]))
    torch.set_num_threads(2)
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                version="support-scaling-v1",
                config=config,
                methods=list(METHODS),
                cohort=train["cohort"],
                backbone=train["backbone"],
                support_fingerprint=digest(support),
                train_cache=train["fingerprint"],
                dev_cache=dev["fingerprint"],
                feature_dim=train["v"].shape[1],
                fit_count=len(METHODS) * len(grid) * len(config["seeds"]),
                scaling_fitted_on="support_only",
                std_floor="max(0.1*median_std_of_each_original_block,1e-6)",
                mlp_width=32,
                test_opened=False,
                source={
                    p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/adaptation.py")]
                },
                note="Exploratory reused dev; no automatic promotion or claim of zero-shot improvement",
            ),
        )
        write_json(stage / "support.json", support)
        write_json(stage / "dev_labels.json", truth)
        arrays, weights, selected = {}, {}, {}
        for method in METHODS:
            candidates, states = [], {}
            for lr, wd in grid:
                key = digest([method, lr, wd])[:12]
                runs = []
                for seed in config["seeds"]:
                    ix = [index[i] for i in support[str(seed)]]
                    start = time.perf_counter()
                    model = fit(
                        train["v"][ix],
                        train["t"][ix],
                        train["labels"][ix],
                        method,
                        seed,
                        lr=lr,
                        weight_decay=wd,
                        epochs=config["epochs"],
                        batch_size=config["batch_size"],
                    )
                    training = time.perf_counter() - start
                    model.predict(dev["v"], dev["t"])
                    start = time.perf_counter()
                    pred = model.predict(dev["v"], dev["t"])
                    inference = time.perf_counter() - start
                    score_key = f"{key}_{seed}"
                    arrays[score_key] = pred["logits"]
                    states[score_key] = {k: x.detach().numpy().copy() for k, x in model.state_dict().items()}
                    result = metrics(dev["labels"], pred["logits"].argmax(1))
                    runs.append(
                        dict(
                            seed=seed,
                            score_key=score_key,
                            metrics=result,
                            training_seconds=training,
                            inference_seconds=inference,
                            parameters=sum(p.numel() for p in model.parameters()),
                        )
                    )
                    print(f"FEW {method} lr={lr} wd={wd} seed={seed} F1={result['macro_f1']:.5f}", flush=True)
                values = [r["metrics"]["macro_f1"] for r in runs]
                candidates.append(
                    dict(
                        lr=lr,
                        weight_decay=wd,
                        runs=runs,
                        mean=float(np.mean(values)),
                        std=float(np.std(values, ddof=1)),
                    )
                )
            best = max(candidates, key=lambda r: (r["mean"], r["weight_decay"], -r["lr"]))
            best["paired_deltas_vs_fixed"] = [
                a["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for a, b in zip(best["runs"], baseline["methods"]["fixed"]["runs"], strict=True)
            ]
            selected[method] = best
            for run in best["runs"]:
                state = states[run["score_key"]]
                restored = AdaptedHead(train["v"].shape[1], method)
                restored.load_state_dict({k: torch.from_numpy(x) for k, x in state.items()})
                np.testing.assert_array_equal(
                    restored.predict(dev["v"], dev["t"])["logits"], arrays[run["score_key"]]
                )
                weights.update({run["score_key"] + "/" + k: x for k, x in state.items()})
            write_json(stage / (method + "_candidates.json"), candidates)
        np.savez_compressed(stage / "dev_scores.npz", **arrays)
        np.savez_compressed(stage / "selected_weights.npz", **weights)
        replayed = 0
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as saved:
            for method in METHODS:
                for candidate in read_json(stage / (method + "_candidates.json")):
                    for run in candidate["runs"]:
                        if metrics(dev["labels"], saved[run["score_key"]].argmax(1)) != run["metrics"]:
                            raise ValueError("Few-shot replay mismatch")
                        replayed += 1
        write_json(
            stage / "comparison.json",
            dict(
                methods=selected,
                baseline=baseline["methods"],
                test_opened=False,
                metric_runs_replayed=replayed,
                automatic_adoption=False,
            ),
        )
        seal_files(stage)


def neutral(study, dataset, output, prototype_path):
    block = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    meta = read_json(Path(prototype_path) / "metadata.json")
    proto = load_prototypes(prototype_path, meta["bank"])
    query_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if proto["metadata"]["identity"]["encoder"][key] != query_encoder[key]:
            raise ValueError("Backbone identity mismatch")
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                version="neutral-observability-v1",
                test_opened=False,
                bank=meta["fingerprint"],
                prototypes=str(prototype_path),
                cohort=block["cohort"],
                fitted_with_support=False,
                source=file_hash(Path("src/fakeddit_v3/zeroshot.py")),
                candidates=[
                    dict(aggregation=a, standardize=s) for a in ["prototype", "max"] for s in [False, True]
                ],
                rule="Image score contrast over five observable classes; Imposter image contrast=0; equal modality coefficients",
                note="Follow-up after raw class-weight offset failure; exploratory, not independent validation",
            ),
        )
        scores, summary = {}, {}
        for aggregation in ["prototype", "max"]:
            for standardize in [False, True]:
                method = "neutral_" + aggregation + ("_standard" if standardize else "")
                out = predict_neutral(
                    block["v"], block["t"], proto, aggregation=aggregation, standardize=standardize
                )
                scores[method] = out["scores"]
                summary[method] = metrics(block["labels"], out["scores"].argmax(1))
                print("ZERO", method, summary[method]["macro_f1"], flush=True)
        np.savez_compressed(stage / "dev_scores.npz", **scores)
        write_json(stage / "dev_labels.json", dict(ids=block["ids"], labels=block["labels"].tolist()))
        with np.load(stage / "dev_scores.npz", allow_pickle=False) as saved:
            for method, result in summary.items():
                if metrics(block["labels"], saved[method].argmax(1)) != result:
                    raise ValueError("Neutral scorer replay mismatch")
        write_json(
            stage / "comparison.json",
            dict(methods=summary, test_opened=False, metric_runs_replayed=len(summary)),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=["zero", "few", "neutral"], required=True)
    parser.add_argument("--prototypes")
    args = parser.parse_args()
    verify_files(args.study)
    if args.phase == "neutral":
        if not args.prototypes:
            parser.error("neutral phase requires --prototypes")
        neutral(Path(args.study), args.dataset, args.output, args.prototypes)
    else:
        (zero if args.phase == "zero" else few)(Path(args.study), args.dataset, args.output)
