"""Audit uncertainty then test support-only pair refinement on frozen features."""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.ambiguity import ambiguity_report, fit_specialists, pair_logits, refine_scores
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block


def execute(config_path, output):
    config = read_json(config_path)
    source = Path(config["base_source"])
    verify_files(source)
    source_plan = read_json(source / "plan.json")
    base = read_json(config["reference_config"])
    chosen = read_json(source / "comparison.json")["admissible"]
    if (
        chosen is None
        or config["test_enabled"] is not False
        or config["quota"] != 64
        or config["seeds"] != base["seeds"]
    ):
        raise ValueError("Frozen shot64 baseline required")
    study = Path(base["study"])
    train = feature_block(base["dataset"], study / "train_cache", "train")
    dev = feature_block(base["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["fingerprint"] != source_plan["train_fingerprint"]
        or dev["fingerprint"] != source_plan["dev_fingerprint"]
    ):
        raise ValueError("Cache mismatch")
    support = source_plan["support"]
    if support != read_json(study / "few_evaluation/support.json"):
        raise ValueError("Original support IDs changed")
    lookup = {k: i for i, k in enumerate(train["ids"])}
    indices = {s: [lookup[k] for k in support[str(s)]] for s in config["seeds"]}
    source_runs = {r["seed"]: r for r in read_json(source / "runs.json") if r["key"] in chosen["keys"]}
    specs = [
        dict(mode="top2", weight=w, gate=g)
        for w, g in itertools.product(config["weights"], config["top2_gates"])
    ]
    specs += [
        dict(mode=m, weight=w, gate="all")
        for m, w in itertools.product(config["all_pair_modes"], config["weights"])
    ]
    x = probe_features(dev["v"], dev["t"], "vtr_raw")
    records, scores, baseline_audits = [], {}, {}
    with exclusive_output(output) as out:
        (out / "specialists").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                source_choice=chosen,
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/ambiguity.py", config_path]
                },
                additional_classifier_labels=0,
                new_backbone_encodings=0,
            ),
        )
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        for seed in config["seeds"]:
            row = source_runs[seed]
            with np.load(source / "heads" / (row["key"] + ".npz"), allow_pickle=False) as data:
                base_model = {k: data[k] for k in data.files}
            z = predict_affine(base_model, x)
            baseline_audits[str(seed)] = ambiguity_report(z, dev["labels"])
            ix = indices[seed]
            groups = [train["group_ids"][i] for i in ix]
            if len(set(groups)) != len(ix):
                raise ValueError("Support groups cannot cross OOF folds")
            folds = np.arange(len(ix)) % config["folds"]
            started = time.perf_counter()
            model, oof = fit_specialists(
                train["v"][ix], train["t"][ix], train["labels"][ix], folds, config["C"]
            )
            fit_seconds = time.perf_counter() - started
            np.savez_compressed(out / "specialists" / f"seed_{seed}.npz", **model)
            np.savez_compressed(out / "specialists" / f"seed_{seed}_oof.npz", **oof)
            pair = pair_logits(model, dev["v"], dev["t"])
            scores[f"base_{seed}"] = z
            scores[f"pairs_{seed}"] = pair
            for number, spec in enumerate(specs):
                start = time.perf_counter()
                revised = refine_scores(z, pair, model, **spec)
                seconds = time.perf_counter() - start
                with np.load(out / "specialists" / f"seed_{seed}.npz", allow_pickle=False) as loaded:
                    replay = refine_scores(z, pair, loaded, **spec)
                    np.testing.assert_allclose(revised, replay, atol=1e-10)
                key = f"variant{number}_seed{seed}"
                pred, old = revised.argmax(1), z.argmax(1)
                records.append(
                    dict(
                        key=key,
                        spec=spec,
                        seed=seed,
                        metrics=metrics(dev["labels"], pred),
                        corrected=int(np.sum((old != dev["labels"]) & (pred == dev["labels"]))),
                        broken=int(np.sum((old == dev["labels"]) & (pred != dev["labels"]))),
                        changed=int(np.sum(old != pred)),
                        fit_specialists_seconds=fit_seconds,
                        refinement_seconds=seconds,
                    )
                )
                scores[key] = revised
            print(
                "PAIR seed",
                seed,
                "completed; baseline errors",
                baseline_audits[str(seed)]["errors"],
                flush=True,
            )
        summaries = []
        for spec in specs:
            runs = [r for r in records if r["spec"] == spec]
            delta = [r["metrics"]["macro_f1"] - source_runs[r["seed"]]["metrics"]["macro_f1"] for r in runs]
            drop = np.mean([source_runs[r["seed"]]["metrics"]["recall"] for r in runs], 0) - np.mean(
                [r["metrics"]["recall"] for r in runs], 0
            )
            rule = config["promotion"]
            passed = (
                np.mean(delta) >= rule["minimum_mean_gain"]
                and sum(d > 0 for d in delta) >= rule["required_seed_wins"]
                and drop.max() <= rule["maximum_recall_drop"]
            )
            summaries.append(
                dict(
                    spec=spec,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                    seed_deltas=delta,
                    recall_drop=drop.tolist(),
                    dev_screen_passed=bool(passed),
                    keys=[r["key"] for r in runs],
                )
            )
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", records)
        write_json(
            out / "ambiguity.json",
            dict(
                baseline=baseline_audits,
                causality_established=False,
                definition="Margin/entropy of model scores, not intrinsic ambiguity of the real-world claim",
            ),
        )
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
    parser.add_argument("--config", default="configs/fakeddit_v3/ambiguity_trials_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output)
