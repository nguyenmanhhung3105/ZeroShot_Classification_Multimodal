"""New-cohort controls inspired by archived fusion and convex linear probing."""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np

from fakeddit_v3.adaptation import probe_features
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
from fakeddit_v3.evaluation import metrics, select_support
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes, probability_fusion


def zero(study, dataset, output):
    block = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    previous = Path("artifacts/fakeddit_v3/legacy_code_trials/original_predict_20261130_v1")
    verify_files(previous)
    query_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for encoder in [proto["metadata"]["identity"]["encoder"], read_json(previous / "encoder.json")]:
        for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
            if encoder[key] != query_encoder[key]:
                raise ValueError("Prototype encoder mismatch")
    means = {name: proto[name].mean(1) for name in ["image", "title"]}
    banks = {"current_mean": means, "current_unit": {k: unit(x) for k, x in means.items()}}
    with np.load(previous / "prototypes.npz", allow_pickle=False) as data:
        banks["legacy_mean_reference"] = {"image": data["six_image"], "title": data["six_title"]}
    rules = {
        "equal_shared": (10, 10, 0.5),
        "shared_image_weight": (10, 10, 0.75),
        "legacy_scales_equal": (100, 25, 0.5),
        "legacy_rule": (100, 25, 0.75),
    }
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="legacy-score-controls-v2",
                cohort=block["cohort"],
                cache=block["fingerprint"],
                rules=rules,
                test_opened=False,
                fitted=False,
                legacy_bank_status="reference_only_wrong_Imposter_taxonomy_not_adoptable",
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path("src/fakeddit_v3/zeroshot.py"),
                        Path("archive/legacy_v2_20261129/src/vlm_project/fakeddit.py"),
                    ]
                },
                note="New dev-only protocol; old settings are controls, not inherited scientific results",
            ),
        )
        scores, results = {}, {}
        for name, bank in banks.items():
            si, st = block["v"] @ bank["image"].T, block["t"] @ bank["title"].T
            for control, z in [
                ("image", si),
                ("title", st),
                ("raw_equal_vt", (si + st) / 2),
                ("raw_weighted_vt", 0.75 * si + 0.25 * st),
            ]:
                key = name + "_" + control
                scores[key] = z
                results[key] = metrics(block["labels"], z.argmax(1))
            for rule, (a, b, w) in rules.items():
                key = name + "_" + rule
                z = probability_fusion(si, st, image_scale=a, title_scale=b, image_weight=w)["scores"]
                scores[key] = z
                results[key] = metrics(block["labels"], z.argmax(1))
                print("ZERO", key, results[key]["macro_f1"], flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=block["ids"], labels=block["labels"].tolist()))
        with np.load(out / "scores.npz", allow_pickle=False) as saved:
            for key, value in results.items():
                if metrics(block["labels"], saved[key].argmax(1)) != value:
                    raise ValueError("Fusion metric replay mismatch")
        write_json(
            out / "comparison.json",
            dict(methods=results, metric_runs_replayed=len(results), test_opened=False),
        )
        seal_files(out)


def few(study, dataset, output):
    from importlib.metadata import version

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    train = feature_block(dataset, study / "train_cache", "train")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    root = study / "few_evaluation"
    old = read_json(root / "comparison.json")
    config = read_json(root / "config.json")
    if (
        old["test_opened"] is not False
        or config["synthetic"]
        or train["synthetic"]
        or dev["synthetic"]
        or train["cohort"] != dev["cohort"]
        or train["cohort"] != old["cohort"]
        or train["backbone"] != dev["backbone"]
        or train["backbone"] != old["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Experiment identity mismatch")
    truth = read_json(root / "dev_labels.json")
    if truth != dict(ids=dev["ids"], labels=dev["labels"].tolist()):
        raise ValueError("Evaluation alignment mismatch")
    support = read_json(root / "support.json")
    rows = [
        dict(id=i, group_id=g, label=int(y), split="train")
        for i, g, y in zip(train["ids"], train["group_ids"], train["labels"], strict=True)
    ]
    for seed in config["seeds"]:
        if support[str(seed)] != select_support(rows, 64, seed):
            raise ValueError("Support changed")
    index = {x: i for i, x in enumerate(train["ids"])}
    methods = ["vt_unit", "vtr_raw", "vtr_unit"]
    grid = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                version="six-way-lbfgs-v1",
                methods=methods,
                C_grid=grid,
                quota=64,
                seeds=config["seeds"],
                fit_count=90,
                solver="lbfgs",
                l1_ratio=0.0,
                class_weight="balanced",
                max_iter=2000,
                tol=1e-6,
                sklearn=version("scikit-learn"),
                cohort=train["cohort"],
                backbone=train["backbone"],
                train_cache=train["fingerprint"],
                dev_cache=dev["fingerprint"],
                support_fingerprint=digest(support),
                test_opened=False,
                original_reference_C=1.0,
                task="six_way_not_binary",
                dropout=False,
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path("src/fakeddit_v3/adaptation.py"),
                        Path("archive/legacy_v2_20261129/src/vlm_project/fakeddit_fewshot_task1.py"),
                    ]
                },
                caveat="Changes solver, regularization and dropout together; not a solver-only causal ablation",
            ),
        )
        write_json(out / "support.json", support)
        write_json(out / "truth.json", truth)
        scores, weights, selected = {}, {}, {}
        for method in methods:
            train_x, dev_x = (
                probe_features(train["v"], train["t"], method),
                probe_features(dev["v"], dev["t"], method),
            )
            candidates, states = [], {}
            for c in grid:
                key = digest([method, c])[:12]
                runs = []
                for seed in config["seeds"]:
                    ix = [index[i] for i in support[str(seed)]]
                    start = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", ConvergenceWarning)
                        model = LogisticRegression(
                            C=c,
                            l1_ratio=0.0,
                            class_weight="balanced",
                            solver="lbfgs",
                            max_iter=2000,
                            tol=1e-6,
                        ).fit(train_x[ix], train["labels"][ix])
                    if not np.array_equal(model.classes_, np.arange(6)):
                        raise ValueError("Six-way class order changed")
                    training = time.perf_counter() - start
                    start = time.perf_counter()
                    z = model.decision_function(dev_x)
                    inference = time.perf_counter() - start
                    np.testing.assert_allclose(z, dev_x @ model.coef_.T + model.intercept_, atol=1e-12)
                    score_key = f"{key}_{seed}"
                    scores[score_key] = z
                    states[score_key] = (model.coef_.copy(), model.intercept_.copy())
                    result = metrics(dev["labels"], z.argmax(1))
                    runs.append(
                        dict(
                            seed=seed,
                            metrics=result,
                            score_key=score_key,
                            training_seconds=training,
                            inference_seconds=inference,
                            iterations=model.n_iter_.tolist(),
                        )
                    )
                    print(f"FEW {method} C={c} seed={seed} F1={result['macro_f1']:.5f}", flush=True)
                values = [r["metrics"]["macro_f1"] for r in runs]
                candidates.append(
                    dict(C=c, runs=runs, mean=float(np.mean(values)), std=float(np.std(values, ddof=1)))
                )
            best = max(candidates, key=lambda r: (r["mean"], -r["C"]))
            selected[method] = best
            for run in best["runs"]:
                coef, bias = states[run["score_key"]]
                weights[run["score_key"] + "_coef"] = coef
                weights[run["score_key"] + "_bias"] = bias
            write_json(out / (method + "_candidates.json"), candidates)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "selected_weights.npz", **weights)
        replayed = 0
        with np.load(out / "scores.npz", allow_pickle=False) as saved:
            for method in methods:
                for candidate in read_json(out / (method + "_candidates.json")):
                    for run in candidate["runs"]:
                        if metrics(dev["labels"], saved[run["score_key"]].argmax(1)) != run["metrics"]:
                            raise ValueError("Probe replay mismatch")
                        replayed += 1
        write_json(
            out / "comparison.json",
            dict(
                methods=selected,
                baseline=old["methods"],
                metric_runs_replayed=replayed,
                test_opened=False,
                automatic_adoption=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=["zero", "few"], required=True)
    args = parser.parse_args()
    verify_files(args.study)
    (zero if args.phase == "zero" else few)(Path(args.study), args.dataset, args.output)
