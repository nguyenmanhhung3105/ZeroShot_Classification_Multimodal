"""Support cross-fitted class-evidence interactions; controlled additive baseline."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import (
    anchor_features,
    class_anchors,
    crossfit_anchor_features,
    fit_affine,
    predict_affine,
)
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
        or config["folds"] != 4
        or base != read_json(config["source_config"])
    ):
        raise ValueError("Fixed shot64 cross-fit protocol required")
    train = feature_block(base["dataset"], Path(base["study"]) / "train_cache", "train")
    dev = feature_block(base["dataset"], Path(base["study"]) / "dev_cache", "dev", role="dev_model")
    if train["fingerprint"] != old["train_fingerprint"] or dev["fingerprint"] != old["dev_fingerprint"]:
        raise ValueError("Cache changed")
    support = old["support"]
    if support != read_json(Path(base["study"]) / "few_evaluation/support.json"):
        raise ValueError("Support changed")
    lookup = {k: i for i, k in enumerate(train["ids"])}
    records, scores = [], {}
    raw_dev = probe_features(dev["v"], dev["t"], "vtr_raw")
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_image_encodings=0,
                previous=str(previous),
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), "src/fakeddit_v3/head_trials.py", config_path]
                },
            ),
        )
        for seed in base["seeds"]:
            ix = [lookup[k] for k in support[str(seed)]]
            v, t, y = train["v"][ix], train["t"][ix], train["labels"][ix]
            folds = np.arange(len(ix)) % config["folds"]
            anchors = class_anchors(v, t, y)
            np.savez_compressed(out / "heads" / f"anchors_{seed}.npz", **anchors, folds=folds)
            raw = probe_features(v, t, "vtr_raw")
            for interaction in [False, True]:
                extra = crossfit_anchor_features(v, t, y, folds, interaction)
                query_extra = anchor_features(dev["v"], dev["t"], anchors, interaction)
                for c, weight in itertools.product(config["C"], config["weights"]):
                    x = np.concatenate([raw, weight * extra], 1)
                    q = np.concatenate([raw_dev, weight * query_extra], 1)
                    model = fit_affine(x, y, c)
                    z = predict_affine(model, q)
                    key = f"interaction{int(interaction)}_C{c}_weight{weight}_seed{seed}"
                    path = out / "heads" / (key + ".npz")
                    np.savez_compressed(path, **model)
                    with np.load(path, allow_pickle=False) as saved:
                        np.testing.assert_allclose(z, predict_affine(saved, q), atol=1e-10)
                    records.append(
                        dict(
                            key=key,
                            interaction=interaction,
                            C=c,
                            weight=weight,
                            seed=seed,
                            metrics=metrics(dev["labels"], z.argmax(1)),
                        )
                    )
                    scores[key] = z
            print("ANCHOR seed", seed, "completed", flush=True)
        summaries = []
        for interaction, c, weight in itertools.product([False, True], config["C"], config["weights"]):
            runs = [r for r in records if (r["interaction"], r["C"], r["weight"]) == (interaction, c, weight)]
            summaries.append(
                dict(
                    interaction=interaction,
                    C=c,
                    weight=weight,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in runs])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in runs], ddof=1)),
                    keys=[r["key"] for r in runs],
                )
            )
        selected = {
            str(interaction): max(
                [r for r in summaries if r["interaction"] == interaction], key=lambda r: r["mean"]
            )
            for interaction in [False, True]
        }
        audits = {}
        baseline = [
            r
            for r in read_json(previous / "runs.json")
            if r["family"] == "flat" and r["params"] == dict(C=100)
        ]
        for family, best in selected.items():
            runs = [next(r for r in records if r["key"] == k) for k in best["keys"]]
            delta = [
                r["metrics"]["macro_f1"] - b["metrics"]["macro_f1"]
                for r, b in zip(runs, baseline, strict=True)
            ]
            drop = np.mean([r["metrics"]["recall"] for r in baseline], 0) - np.mean(
                [r["metrics"]["recall"] for r in runs], 0
            )
            with np.load(out / "heads" / (best["keys"][0] + ".npz"), allow_pickle=False) as saved:
                model = {k: saved[k] for k in saved.files}
            with np.load(out / "heads" / "anchors_11.npz", allow_pickle=False) as saved:
                anchors = {k: saved[k] for k in ["image_anchors", "title_anchors"]}

            def classify(v, t, model=model, anchors=anchors, best=best):
                x = np.concatenate(
                    [
                        probe_features(v, t, "vtr_raw"),
                        best["weight"] * anchor_features(v, t, anchors, best["interaction"]),
                    ],
                    1,
                )
                return predict_affine(model, x)

            interaction = interaction_audit(classify, dev["v"], dev["t"], derangement(dev["group_ids"], 11))
            audits[family] = dict(
                seed_deltas=delta,
                recall_drop=drop.tolist(),
                interaction=interaction_summary(interaction),
                dev_screen_passed=bool(
                    np.mean(delta) >= 0.01 and sum(d > 0 for d in delta) == 5 and drop.max() <= 0.03
                ),
                independent_superiority_established=False,
            )
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "truth.json", dict(ids=dev["ids"], labels=dev["labels"].tolist()))
        write_json(out / "runs.json", records)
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
    parser.add_argument("--config", default="configs/fakeddit_v3/anchor_trials_v1.json")
    parser.add_argument("--previous", default="artifacts/fakeddit_v3/diagnostics/hierarchy_kernel_v1")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.previous, args.output)
