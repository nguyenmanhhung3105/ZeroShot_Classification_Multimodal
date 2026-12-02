"""Bounded dev-only rounds: hierarchy, relation kernels, and separately labelled learning curves."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import SEEDS, digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import binary_metrics_from_six, metrics, select_support
from fakeddit_v3.head_trials import (
    fit_affine,
    fit_hierarchy,
    fit_rbf,
    hierarchical_scores,
    log_softmax,
    predict_affine,
    predict_hierarchy,
    predict_rbf,
)
from fakeddit_v3.relations import derangement, interaction_audit, interaction_summary
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes, predict


def zero_round(dev, study, scale):
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    if digest(proto["metadata"]["identity"]["encoder"]) != dev["backbone"]:
        raise ValueError("Prototype/backbone mismatch")
    image, title = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    fi, ft = [unit(p[1:].mean(0)[None])[0] for p in [image, title]]
    results, arrays = {}, {}
    for method, w in [("prototype_image", 1), ("prototype_vt", 0.5), ("weighted_vt", 0.75)]:
        z = predict(dev["v"], dev["t"], proto, method)["scores"]
        b = scale * (w * (dev["v"] @ (fi - image[0])) + (1 - w) * (dev["t"] @ (ft - title[0])))
        lse = np.logaddexp.reduce(scale * z[:, 1:], axis=1)
        identity = hierarchical_scores(lse - scale * z[:, 0], scale * z[:, 1:])
        np.testing.assert_allclose(identity, log_softmax(scale * z), atol=1e-6)
        candidates = {
            method: z,
            method + "_hierarchical_prototype": hierarchical_scores(b, scale * z[:, 1:]),
            method + "_equal_binary_prior": hierarchical_scores(
                lse - np.log(5) - scale * z[:, 0], scale * z[:, 1:]
            ),
        }
        for key, scores in candidates.items():
            arrays[key] = scores
            results[key] = metrics(dev["labels"], scores.argmax(1))
    return results, arrays


def replay(model_path, family, x, support_features=None):
    with np.load(model_path, allow_pickle=False) as saved:
        model = {k: saved[k] for k in saved.files}
    if family.startswith("rbf"):
        model["support_features"] = support_features
    predictor = (
        predict_hierarchy
        if family == "hierarchy"
        else (predict_rbf if family.startswith("rbf") else predict_affine)
    )
    return predictor(model, x)


def all_train_control(config_path, output):
    """Single fixed-C label-budget control; not few-shot and not a new method."""
    config = read_json(config_path)
    study = Path(config["study"])
    train = feature_block(config["dataset"], study / "train_cache", "train")
    dev = feature_block(config["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        config["test_enabled"] is not False
        or train["cohort"] != config["cohort"]
        or train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Train/dev protocol mismatch")
    x, q = [probe_features(b["v"], b["t"], "vtr_raw") for b in [train, dev]]
    with exclusive_output(output) as stage:
        start = time.perf_counter()
        model = fit_affine(x, train["labels"], config["learning_curve_C"])
        seconds = time.perf_counter() - start
        z = predict_affine(model, q)
        np.savez_compressed(stage / "head.npz", **model)
        np.savez_compressed(stage / "scores.npz", scores=z)
        write_json(
            stage / "report.json",
            dict(
                version="all-train-label-budget-control-v1",
                C=config["learning_curve_C"],
                train_count=len(train["ids"]),
                query_count=len(dev["ids"]),
                support_ids=train["ids"],
                query_ids=dev["ids"],
                truth=dev["labels"].tolist(),
                metrics=metrics(dev["labels"], z.argmax(1)),
                fit_seconds=seconds,
                seed_std=None,
                note="One deterministic fit on all train; not shot64, not a new method",
                test_opened=False,
                source={p: file_hash(p) for p in [str(Path(__file__)), config_path]},
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
            ),
        )
        seal_files(stage)
    print("ALL TRAIN CONTROL", len(train["ids"]), metrics(dev["labels"], z.argmax(1))["macro_f1"], flush=True)


def execute(config_path, output):
    config = read_json(config_path)
    study = Path(config["study"])
    train = feature_block(config["dataset"], study / "train_cache", "train")
    dev = feature_block(config["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        config["test_enabled"] is not False
        or config["seeds"] != SEEDS
        or train["backbone"] != dev["backbone"]
        or train["cohort"] != dev["cohort"]
        or dev["cohort"] != config["cohort"]
        or config["quota"] != 64
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Frozen few-shot/cohort/split mismatch")
    rows = [
        dict(id=k, label=int(y), group_id=g, split="train")
        for k, y, g in zip(train["ids"], train["labels"], train["group_ids"], strict=True)
    ]
    support = {str(s): select_support(rows, 64, s) for s in SEEDS}
    if support != read_json(study / "few_evaluation/support.json"):
        raise ValueError("Original support ID mismatch")
    lookup = {key: i for i, key in enumerate(train["ids"])}
    specs = [("flat", dict(C=c)) for c in config["flat_C"]]
    specs += [
        ("hierarchy", dict(C=c, balance=b))
        for c, b in itertools.product(config["hierarchy_C"], config["binary_balance"])
    ]
    specs += [
        (family, dict(gamma=g, ridge=r))
        for family in ["rbf_vt", "rbf_vtr"]
        for g, r in itertools.product(config["rbf_gamma"], config["rbf_ridge"])
    ]
    if any(sum(f == family for f, _ in specs) != 6 for family in ["flat", "hierarchy", "rbf_vt", "rbf_vtr"]):
        raise ValueError("Exactly six configurations per family required")
    x = {kind: probe_features(train["v"], train["t"], kind) for kind in ["vt_unit", "vtr_raw"]}
    q = {kind: probe_features(dev["v"], dev["t"], kind) for kind in x}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                ids=dev["ids"],
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/head_trials.py", config_path]
                },
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_image_encodings=0,
                backbone_updated=False,
                method_search_exploratory=True,
                families_configurations=24,
            ),
        )
        write_json(
            out / "truth.json",
            dict(ids=dev["ids"], labels=dev["labels"].tolist(), group_ids=dev["group_ids"]),
        )
        zero_metrics, zero_arrays = zero_round(dev, study, config["zero_scale"])
        write_json(out / "zero.json", zero_metrics)
        np.savez_compressed(out / "zero_scores.npz", **zero_arrays)
        records, saved_scores = [], {}
        for number, (family, params) in enumerate(specs):
            kind = "vt_unit" if family == "rbf_vt" else "vtr_raw"
            for seed in SEEDS:
                indices = [lookup[k] for k in support[str(seed)]]
                a, y = x[kind][indices], train["labels"][indices]
                started = time.perf_counter()
                if family == "flat":
                    model = fit_affine(a, y, params["C"])
                    predictor = predict_affine
                elif family == "hierarchy":
                    model = fit_hierarchy(a, y, params["C"], binary_balance=params["balance"])
                    predictor = predict_hierarchy
                else:
                    model = fit_rbf(a, y, params["gamma"], params["ridge"])
                    predictor = predict_rbf
                fit_seconds = time.perf_counter() - started
                started = time.perf_counter()
                z = predictor(model, q[kind])
                inference_seconds = time.perf_counter() - started
                key = f"{family}_{number}_seed{seed}"
                path = out / "heads" / (key + ".npz")
                shared = None
                if family.startswith("rbf"):
                    shared = model["support_features"]
                    # Same vectors reconstructed from the already fingerprinted
                    # shared cache + frozen support IDs, not copied for each fit.
                    portable = {k: v for k, v in model.items() if k != "support_features"}
                else:
                    portable = model
                np.savez_compressed(path, **portable)
                np.testing.assert_allclose(z, replay(path, family, q[kind], shared), atol=1e-10)
                saved_scores[key] = z
                record = dict(
                    key=key,
                    family=family,
                    params=params,
                    seed=seed,
                    metrics=metrics(dev["labels"], z.argmax(1)),
                    binary_derived=binary_metrics_from_six(dev["labels"], z.argmax(1)),
                    fit_seconds=fit_seconds,
                    inference_seconds=inference_seconds,
                    artifact_bytes=path.stat().st_size,
                )
                if family == "hierarchy":
                    b = (q[kind] @ model["binary_weight"].T + model["binary_bias"]).ravel()
                    subtype = q[kind] @ model["subtype_weight"].T + model["subtype_bias"]
                    hard = np.where(b > 0, subtype.argmax(1) + 1, 0)
                    record["hard_cascade_metrics"] = metrics(dev["labels"], hard)
                    record["binary_routing_errors"] = dict(
                        true_sent_to_fake=int(np.sum((dev["labels"] == 0) & (b > 0))),
                        fake_sent_to_true=int(np.sum((dev["labels"] > 0) & (b <= 0))),
                    )
                    saved_scores[key + "_hard_predictions"] = hard
                records.append(record)
            print(
                "COMPLETE",
                family,
                params,
                "mean F1",
                float(np.mean([r["metrics"]["macro_f1"] for r in records[-5:]])),
                flush=True,
            )
        np.savez_compressed(out / "few_scores.npz", **saved_scores)
        write_json(out / "runs.json", records)
        summaries = []
        for family, params in specs:
            runs = [r for r in records if r["family"] == family and r["params"] == params]
            summaries.append(
                dict(
                    family=family,
                    params=params,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                    keys=[r["key"] for r in runs],
                )
            )
        selected = {
            f: max([r for r in summaries if r["family"] == f], key=lambda r: r["mean"])
            for f in ["flat", "hierarchy", "rbf_vt", "rbf_vtr"]
        }
        baseline = next(r for r in summaries if r["family"] == "flat" and r["params"] == dict(C=100))
        by_key = {r["key"]: r for r in records}
        audits = {}
        for family, best in selected.items():
            runs = [by_key[k] for k in best["keys"]]
            delta = [
                r["metrics"]["macro_f1"] - by_key[b]["metrics"]["macro_f1"]
                for r, b in zip(runs, baseline["keys"], strict=True)
            ]
            recall_drop = np.mean([by_key[b]["metrics"]["recall"] for b in baseline["keys"]], 0) - np.mean(
                [r["metrics"]["recall"] for r in runs], 0
            )
            rule = config["promotion"]
            passes = (
                np.mean(delta) >= rule["minimum_mean_gain"]
                and sum(d > 0 for d in delta) >= rule["required_seed_wins"]
                and recall_drop.max() <= rule["maximum_recall_drop"]
            )
            audits[family] = dict(
                seed_deltas=delta,
                recall_drop=recall_drop.tolist(),
                dev_screen_passed=bool(passes),
                independent_superiority_established=False,
            )
        # Selected models still need interaction checks on raw class/margin scores.
        for family, best in selected.items():
            key = best["keys"][0]
            seed = SEEDS[0]
            ix = [lookup[k] for k in support[str(seed)]]
            kind = "vt_unit" if family == "rbf_vt" else "vtr_raw"
            a = x[kind][ix]
            a = a / np.linalg.norm(a, axis=1, keepdims=True) if family.startswith("rbf") else None

            def classify(v, t, family=family, key=key, kind=kind, a=a):
                return replay(out / "heads" / (key + ".npz"), family, probe_features(v, t, kind), a)

            interaction = interaction_audit(classify, dev["v"], dev["t"], derangement(dev["group_ids"], seed))
            audits[family]["interaction_seed11"] = interaction_summary(interaction)
        # Label-budget diagnostic, kept separate from shot64 method comparison.
        curve, curve_scores = [], {}
        for quota in config["learning_curve_quotas"]:
            for seed in SEEDS:
                ids = select_support(rows, quota, seed)
                ix = [lookup[k] for k in ids]
                model = fit_affine(x["vtr_raw"][ix], train["labels"][ix], config["learning_curve_C"])
                z = predict_affine(model, q["vtr_raw"])
                key = f"shot{quota}_seed{seed}"
                np.savez_compressed(out / "heads" / (key + ".npz"), **model)
                curve_scores[key] = z
                curve.append(
                    dict(quota=quota, seed=seed, support_ids=ids, metrics=metrics(dev["labels"], z.argmax(1)))
                )
            print("CURVE", quota, float(np.mean([r["metrics"]["macro_f1"] for r in curve[-5:]])), flush=True)
        write_json(
            out / "learning_curve.json",
            dict(
                runs=curve, note="Increased quota changes label budget; not a method improvement under shot64"
            ),
        )
        np.savez_compressed(out / "curve_scores.npz", **curve_scores)
        write_json(
            out / "comparison.json",
            dict(
                selected=selected,
                all_configurations=summaries,
                baseline=baseline,
                audits=audits,
                test_opened=False,
                calibrated=False,
                semantic_relation_validated=False,
                superiority_established=False,
                note="Dev search only; repeated dev cannot establish independent superiority",
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/hierarchy_trials_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--all-train-control", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.all_train_control:
            all_train_control(args.config, args.output)
        else:
            execute(args.config, args.output)
