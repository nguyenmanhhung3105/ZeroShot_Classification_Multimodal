"""Compare support-only block regularization with identical shot64 and cached features."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import branch_contributions, fit_block_head, fit_shared_covariance
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.relations import derangement, interaction_audit, interaction_summary
from fakeddit_v3.workflow import feature_block


def execute(config_path, previous, output):
    config, previous = read_json(config_path), Path(previous)
    verify_files(previous)
    old = read_json(previous / "plan.json")
    base = old["config"]
    if (
        config["test_enabled"] is not False
        or config["quota"] != 64
        or config["seeds"] != base["seeds"]
        or base != read_json(config["source_config"])
    ):
        raise ValueError("Frozen shot64 protocol required")
    train = feature_block(base["dataset"], Path(base["study"]) / "train_cache", "train")
    dev = feature_block(base["dataset"], Path(base["study"]) / "dev_cache", "dev", role="dev_model")
    if train["fingerprint"] != old["train_fingerprint"] or dev["fingerprint"] != old["dev_fingerprint"]:
        raise ValueError("Feature cache changed")
    support = old["support"]
    if support != read_json(Path(base["study"]) / "few_evaluation/support.json"):
        raise ValueError("Support changed")
    lookup = {key: i for i, key in enumerate(train["ids"])}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    baseline = [
        r for r in read_json(previous / "runs.json") if r["family"] == "flat" and r["params"] == dict(C=100)
    ]
    records, scores = [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/block_heads.py", config_path]
                },
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                previous=str(previous),
                test_opened=False,
                new_image_encodings=0,
                additional_train_labels=0,
            ),
        )
        for method, c in itertools.product(config["methods"], config["C"]):
            for seed in config["seeds"]:
                ix = [lookup[k] for k in support[str(seed)]]
                started = time.perf_counter()
                model, scaling = fit_block_head(
                    train["v"][ix], train["t"][ix], train["labels"][ix], c, method
                )
                fit_seconds = time.perf_counter() - started
                started = time.perf_counter()
                z = predict_affine(model, q)
                infer_seconds = time.perf_counter() - started
                key = f"{method}_C{c}_seed{seed}"
                path = out / "heads" / (key + ".npz")
                np.savez_compressed(path, **model, **scaling)
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_allclose(predict_affine(saved, q), z, atol=1e-10)
                records.append(
                    dict(
                        key=key,
                        method=method,
                        C=c,
                        seed=seed,
                        metrics=metrics(dev["labels"], z.argmax(1)),
                        fit_seconds=fit_seconds,
                        inference_seconds=infer_seconds,
                        artifact_bytes=path.stat().st_size,
                    )
                )
                scores[key] = z
            print(method, c, float(np.mean([r["metrics"]["macro_f1"] for r in records[-5:]])), flush=True)
        summaries = []
        for method, c in itertools.product(config["methods"], config["C"]):
            runs = [r for r in records if r["method"] == method and r["C"] == c]
            summaries.append(
                dict(
                    method=method,
                    C=c,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                    keys=[r["key"] for r in runs],
                )
            )
        audits = {}
        for row in summaries:
            runs = [next(r for r in records if r["key"] == key) for key in row["keys"]]
            delta = [
                r["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for r, b in zip(runs, baseline, strict=True)
            ]
            drop = np.mean([r["metrics"]["recall"] for r in baseline], 0) - np.mean(
                [r["metrics"]["recall"] for r in runs], 0
            )
            rule = config["promotion"]
            passed = (
                np.mean(delta) >= rule["minimum_mean_gain"]
                and sum(d > 0 for d in delta) >= rule["required_seed_wins"]
                and drop.max() <= rule["maximum_recall_drop"]
            )
            row.update(seed_deltas=delta, recall_drop=drop.tolist(), dev_screen_passed=bool(passed))
        selected = max(summaries, key=lambda r: r["mean"])
        eligible = [r for r in summaries if r["dev_screen_passed"]]
        admissible = max(eligible, key=lambda r: r["mean"]) if eligible else None
        for name, row in [("best_mean", selected), ("admissible", admissible)]:
            if row is None:
                continue
            with np.load(out / "heads" / (row["keys"][0] + ".npz"), allow_pickle=False) as saved:
                model = {k: saved[k] for k in saved.files}
            np.testing.assert_allclose(
                branch_contributions(model, dev["v"], dev["t"]).sum(1), scores[row["keys"][0]], atol=1e-8
            )

            def classify(v, t, model=model):
                return predict_affine(model, probe_features(v, t, "vtr_raw"))

            audit = interaction_audit(classify, dev["v"], dev["t"], derangement(dev["group_ids"], 11))
            audits[name] = interaction_summary(audit)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        write_json(out / "runs.json", records)
        write_json(
            out / "comparison.json",
            dict(
                best_mean=selected,
                admissible=admissible,
                all_configurations=summaries,
                interaction_audits=audits,
                test_opened=False,
                superiority_established=False,
                note="Repeated-dev exploratory screen, same architecture parameter count; independent validation still needed",
            ),
        )
        seal_files(out)


def covariance_trial(config_path, output):
    config = read_json(config_path)
    base = read_json(config["reference_config"])
    source = Path(config["base_source"])
    verify_files(source)
    old = read_json(source / "plan.json")
    chosen = read_json(source / "comparison.json")["admissible"]
    if config["test_enabled"] is not False or config["quota"] != 64 or config["seeds"] != base["seeds"]:
        raise ValueError("Frozen covariance trial required")
    study = Path(base["study"])
    train = feature_block(base["dataset"], study / "train_cache", "train")
    dev = feature_block(base["dataset"], study / "dev_cache", "dev", role="dev_model")
    if train["fingerprint"] != old["train_fingerprint"] or dev["fingerprint"] != old["dev_fingerprint"]:
        raise ValueError("Cache changed")
    baseline = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in chosen["keys"]}
    support = old["support"]
    lookup = {k: i for i, k in enumerate(train["ids"])}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    records, scores = [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                test_opened=False,
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/block_heads.py", config_path]
                },
            ),
        )
        for method, shrinkage in itertools.product(config["methods"], config["shrinkage"]):
            for seed in config["seeds"]:
                ix = [lookup[k] for k in support[str(seed)]]
                model = fit_shared_covariance(
                    train["v"][ix], train["t"][ix], train["labels"][ix], shrinkage, method
                )
                with np.load(
                    source / "heads" / (baseline[seed]["key"] + ".npz"), allow_pickle=False
                ) as saved:
                    original = {k: saved[k] for k in saved.files}
                x = probe_features(train["v"][ix], train["t"][ix], "vtr_raw")
                scale = float(
                    predict_affine(original, x).std(1).mean()
                    / max(float(predict_affine(model, x).std(1).mean()), 1e-6)
                )
                w = config["blend_weight"]
                mixed = dict(
                    weight=(1 - w) * original["weight"] + w * scale * model["weight"],
                    bias=(1 - w) * original["bias"] + w * scale * model["bias"],
                    classes=np.arange(6),
                )
                for mode, m in [("standalone", model), ("blend", mixed)]:
                    key = f"{method}_{shrinkage}_{mode}_seed{seed}"
                    z = predict_affine(m, q)
                    scores[key] = z
                    np.savez_compressed(out / "heads" / (key + ".npz"), **m)
                    records.append(
                        dict(
                            key=key,
                            seed=seed,
                            method=method,
                            shrinkage=shrinkage,
                            mode=mode,
                            metrics=metrics(dev["labels"], z.argmax(1)),
                        )
                    )
            print(
                "COVARIANCE",
                method,
                shrinkage,
                [
                    (
                        mode,
                        float(
                            np.mean([r["metrics"]["macro_f1"] for r in records[-10:] if r["mode"] == mode])
                        ),
                    )
                    for mode in ["standalone", "blend"]
                ],
                flush=True,
            )
        summaries = []
        for method, shrinkage, mode in itertools.product(
            config["methods"], config["shrinkage"], ["standalone", "blend"]
        ):
            group = [
                r for r in records if (r["method"], r["shrinkage"], r["mode"]) == (method, shrinkage, mode)
            ]
            delta = [r["metrics"]["macro_f1"] - baseline[r["seed"]]["metrics"]["macro_f1"] for r in group]
            drop = np.mean([baseline[r["seed"]]["metrics"]["recall"] for r in group], 0) - np.mean(
                [r["metrics"]["recall"] for r in group], 0
            )
            summaries.append(
                dict(
                    method=method,
                    shrinkage=shrinkage,
                    mode=mode,
                    keys=[r["key"] for r in group],
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in group])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in group], ddof=1)),
                    seed_deltas=delta,
                    recall_drop=drop.tolist(),
                    dev_screen_passed=bool(
                        np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                    ),
                )
            )
        write_json(out / "runs.json", records)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        eligible = [r for r in summaries if r["dev_screen_passed"]]
        write_json(
            out / "comparison.json",
            dict(
                all_configurations=summaries,
                best_mean=max(summaries, key=lambda r: r["mean"]),
                admissible=max(eligible, key=lambda r: r["mean"]) if eligible else None,
                test_opened=False,
                independent_superiority=False,
            ),
        )
        seal_files(out)


def affine_consensus(config_path, output):
    config = read_json(config_path)
    base = read_json(config["reference_config"])
    study = Path(base["study"])
    source, prior_source, covariance_source = [
        Path(config[k]) for k in ["base_source", "prior_source", "covariance_source"]
    ]
    for p in [source, prior_source, covariance_source]:
        verify_files(p)
    old = read_json(source / "plan.json")
    support = old["support"]
    if config["test_enabled"] is not False or config["quota"] != 64 or config["seeds"] != base["seeds"]:
        raise ValueError("Same-support affine protocol required")
    for p in [prior_source, covariance_source]:
        if read_json(p / "plan.json")["support"] != support:
            raise ValueError("Support mismatch")
    train = feature_block(base["dataset"], study / "train_cache", "train")
    dev = feature_block(base["dataset"], study / "dev_cache", "dev", role="dev_model")
    for p in [source, prior_source, covariance_source]:
        plan = read_json(p / "plan.json")
        if train["fingerprint"] != plan["train_fingerprint"] or dev["fingerprint"] != plan["dev_fingerprint"]:
            raise ValueError("Cache mismatch")
    baseline_choice = read_json(source / "comparison.json")["admissible"]
    originals = read_json(source / "runs.json")
    priors = read_json(prior_source / "runs.json")
    covariances = read_json(covariance_source / "runs.json")
    baseline = {r["seed"]: r for r in originals if r["key"] in baseline_choice["keys"]}
    lookup = {k: i for i, k in enumerate(train["ids"])}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    records, scores = [], {}

    def load(path):
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                test_opened=False,
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                source={p: file_hash(p) for p in [str(Path(__file__)), config_path]},
                additional_classifier_labels=0,
            ),
        )
        for seed in config["seeds"]:
            ix = [lookup[k] for k in support[str(seed)]]
            x = probe_features(train["v"][ix], train["t"][ix], "vtr_raw")
            a = next(
                r
                for r in priors
                if r["seed"] == seed
                and r["bank"] == "original"
                and r["C"] == 100
                and r["prior_strength"] == 30
            )
            a_model = load(prior_source / "heads" / (a["key"] + ".npz"))
            scale_a = float(predict_affine(a_model, x).std(1).mean())
            for secondary in config["secondary"]:
                if secondary == "coordinate_std":
                    b = next(
                        r
                        for r in originals
                        if r["seed"] == seed and r["method"] == "coordinate_std" and r["C"] == 0.1
                    )
                    b_model = load(source / "heads" / (b["key"] + ".npz"))
                else:
                    b = next(
                        r
                        for r in covariances
                        if r["seed"] == seed
                        and r["method"] == "block_rms_relation_half"
                        and r["shrinkage"] == 0.7
                        and r["mode"] == "standalone"
                    )
                    b_model = load(covariance_source / "heads" / (b["key"] + ".npz"))
                scale = scale_a / max(float(predict_affine(b_model, x).std(1).mean()), 1e-6)
                for w in config["weights"]:
                    m = dict(
                        weight=(1 - w) * a_model["weight"] + w * scale * b_model["weight"],
                        bias=(1 - w) * a_model["bias"] + w * scale * b_model["bias"],
                        classes=np.arange(6),
                    )
                    key = f"{secondary}_weight{w}_seed{seed}"
                    z = predict_affine(m, q)
                    np.testing.assert_allclose(
                        z,
                        (1 - w) * predict_affine(a_model, q) + w * scale * predict_affine(b_model, q),
                        atol=1e-8,
                    )
                    np.savez_compressed(out / "heads" / (key + ".npz"), **m)
                    scores[key] = z
                    records.append(
                        dict(
                            key=key,
                            seed=seed,
                            secondary=secondary,
                            weight=w,
                            scale=scale,
                            metrics=metrics(dev["labels"], z.argmax(1)),
                        )
                    )
        summaries = []
        for secondary, w in itertools.product(config["secondary"], config["weights"]):
            group = [r for r in records if (r["secondary"], r["weight"]) == (secondary, w)]
            delta = [r["metrics"]["macro_f1"] - baseline[r["seed"]]["metrics"]["macro_f1"] for r in group]
            drop = np.mean([baseline[r["seed"]]["metrics"]["recall"] for r in group], 0) - np.mean(
                [r["metrics"]["recall"] for r in group], 0
            )
            summaries.append(
                dict(
                    secondary=secondary,
                    weight=w,
                    keys=[r["key"] for r in group],
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in group])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in group], ddof=1)),
                    seed_deltas=delta,
                    recall_drop=drop.tolist(),
                    dev_screen_passed=bool(
                        np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                    ),
                )
            )
        write_json(out / "runs.json", records)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        eligible = [r for r in summaries if r["dev_screen_passed"]]
        write_json(
            out / "comparison.json",
            dict(
                all_configurations=summaries,
                best_mean=max(summaries, key=lambda r: r["mean"]),
                admissible=max(eligible, key=lambda r: r["mean"]) if eligible else None,
                test_opened=False,
                independent_superiority=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/block_regularization_v1.json")
    parser.add_argument("--previous", default="artifacts/fakeddit_v3/diagnostics/hierarchy_kernel_v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--covariance", action="store_true")
    parser.add_argument("--affine-consensus", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.affine_consensus:
            affine_consensus(args.config, args.output)
        elif args.covariance:
            covariance_trial(args.config, args.output)
        else:
            execute(args.config, args.previous, args.output)
