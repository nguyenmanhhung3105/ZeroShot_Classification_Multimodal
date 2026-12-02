"""Second exploratory round: same shot64, fixed feature cache, maximum-margin objectives."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import fit_margin, predict_margin
from fakeddit_v3.relations import derangement, interaction_audit, interaction_summary
from fakeddit_v3.workflow import feature_block


def execute(config_path, previous, output):
    config, previous = read_json(config_path), Path(previous)
    verify_files(previous)
    old_plan = read_json(previous / "plan.json")
    base = old_plan["config"]
    if config["test_enabled"] is not False or config["quota"] != 64 or old_plan["test_opened"] is not False:
        raise ValueError("Fixed shot64 dev-only protocol required")
    if base != read_json(config["source_config"]):
        raise ValueError("Source protocol changed")
    train = feature_block(base["dataset"], Path(base["study"]) / "train_cache", "train")
    dev = feature_block(base["dataset"], Path(base["study"]) / "dev_cache", "dev", role="dev_model")
    if (
        train["fingerprint"] != old_plan["train_fingerprint"]
        or dev["fingerprint"] != old_plan["dev_fingerprint"]
    ):
        raise ValueError("Cache changed")
    support = old_plan["support"]
    if support != read_json(Path(base["study"]) / "few_evaluation/support.json"):
        raise ValueError("Original support changed")
    lookup = {key: i for i, key in enumerate(train["ids"])}
    x, q = [probe_features(block["v"], block["t"], config["feature"]) for block in [train, dev]]
    specs = [dict(kind="linear", C=c) for c in config["linear_C"]]
    specs += [
        dict(kind="poly", C=c, degree=d)
        for c, d in itertools.product(config["poly_C"], config["poly_degree"])
    ]
    specs += [
        dict(kind="rbf", C=c, gamma=g) for c, g in itertools.product(config["rbf_C"], config["rbf_gamma"])
    ]
    if any(sum(s["kind"] == kind for s in specs) != 6 for kind in ["linear", "poly", "rbf"]):
        raise ValueError("Six fixed settings per family required")
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                previous=str(previous),
                support=support,
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/head_trials.py", config_path]
                },
                test_opened=False,
                query_ids=dev["ids"],
                new_image_encodings=0,
            ),
        )
        scores, records = {}, []
        for number, spec in enumerate(specs):
            for seed in base["seeds"]:
                ix = [lookup[k] for k in support[str(seed)]]
                start = time.perf_counter()
                model = fit_margin(
                    x[ix],
                    train["labels"][ix],
                    spec["C"],
                    spec["kind"],
                    degree=spec.get("degree", 2),
                    gamma=spec.get("gamma", 1),
                )
                train_seconds = time.perf_counter() - start
                start = time.perf_counter()
                z = predict_margin(model, q)
                infer_seconds = time.perf_counter() - start
                key = f"{spec['kind']}_{number}_seed{seed}"
                arrays = {k: v for k, v in model.items() if k != "support_features"}
                path = out / "heads" / (key + ".npz")
                np.savez_compressed(path, **arrays)
                with np.load(path, allow_pickle=False) as saved:
                    replay = {k: saved[k] for k in saved.files}
                    replay["support_features"] = model["support_features"]
                    np.testing.assert_allclose(z, predict_margin(replay, q), atol=1e-10)
                records.append(
                    dict(
                        key=key,
                        spec=spec,
                        seed=seed,
                        metrics=metrics(dev["labels"], z.argmax(1)),
                        fit_seconds=train_seconds,
                        inference_seconds=infer_seconds,
                        artifact_bytes=path.stat().st_size,
                    )
                )
                scores[key] = z
            print(
                "MARGIN", spec, float(np.mean([r["metrics"]["macro_f1"] for r in records[-5:]])), flush=True
            )
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", records)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        summaries = []
        for spec in specs:
            runs = [r for r in records if r["spec"] == spec]
            summaries.append(
                dict(
                    spec=spec,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                    keys=[r["key"] for r in runs],
                )
            )
        selected = {
            kind: max([s for s in summaries if s["spec"]["kind"] == kind], key=lambda s: s["mean"])
            for kind in ["linear", "poly", "rbf"]
        }
        baseline = [
            r
            for r in read_json(previous / "runs.json")
            if r["family"] == "flat" and r["params"] == dict(C=100)
        ]
        audits = {}
        for kind, best in selected.items():
            runs = [next(r for r in records if r["key"] == k) for k in best["keys"]]
            delta = [
                r["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for r, b in zip(runs, baseline, strict=True)
            ]
            drop = np.mean([b["metrics"]["recall"] for b in baseline], 0) - np.mean(
                [r["metrics"]["recall"] for r in runs], 0
            )
            key = best["keys"][0]
            ix = [lookup[k] for k in support[str(base["seeds"][0])]]
            with np.load(out / "heads" / (key + ".npz"), allow_pickle=False) as saved:
                model = {k: saved[k] for k in saved.files}
            model["support_features"] = x[ix] / np.linalg.norm(x[ix], axis=1, keepdims=True)

            def classify(v, t, model=model):
                return predict_margin(model, probe_features(v, t, config["feature"]))

            interaction = interaction_audit(classify, dev["v"], dev["t"], derangement(dev["group_ids"], 11))
            audits[kind] = dict(
                seed_deltas=delta,
                recall_drop=drop.tolist(),
                interaction=interaction_summary(interaction),
                dev_screen_passed=bool(
                    np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                ),
                independent_superiority_established=False,
            )
        write_json(
            out / "comparison.json",
            dict(
                selected=selected,
                all_configurations=summaries,
                audits=audits,
                test_opened=False,
                superiority_established=False,
                semantic_validation_complete=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/margin_trials_v1.json")
    parser.add_argument("--previous", default="artifacts/fakeddit_v3/diagnostics/hierarchy_kernel_v1")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.previous, args.output)
