"""Compose frozen semantic-prior heads and support-trained top-two specialists."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.ambiguity import pair_logits, refine_scores
from fakeddit_v3.block_heads import fit_prompt_prior
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def weights(path):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k] for k in saved.files}


def execute(config_path, output):
    config = read_json(config_path)
    base = read_json(config["reference_config"])
    study = Path(base["study"])
    prior_source, pair_source, base_source = [
        Path(config[k]) for k in ["prior_source", "pair_source", "base_source"]
    ]
    for p in [prior_source, pair_source, base_source]:
        verify_files(p)
    if config["test_enabled"] is not False or config["quota"] != 64 or config["bank"] != "original":
        raise ValueError("Locked shot64 composition required")
    support = read_json(base_source / "plan.json")["support"]
    for p in [prior_source, pair_source]:
        if read_json(p / "plan.json")["support"] != support:
            raise ValueError("Support mismatch")
    train = feature_block(base["dataset"], study / "train_cache", "train")
    dev = feature_block(base["dataset"], study / "dev_cache", "dev", role="dev_model")
    for p in [prior_source, pair_source, base_source]:
        plan = read_json(p / "plan.json")
        if plan["train_fingerprint"] != train["fingerprint"] or plan["dev_fingerprint"] != dev["fingerprint"]:
            raise ValueError("Cache changed")
    lookup = {k: i for i, k in enumerate(train["ids"])}
    raw = probe_features(dev["v"], dev["t"], "vtr_raw")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    image, title = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    selection = read_json(base_source / "comparison.json")["admissible"]
    base_runs = {r["seed"]: r for r in read_json(base_source / "runs.json") if r["key"] in selection["keys"]}
    prior_runs = read_json(prior_source / "runs.json")
    records, scores = [], {}
    specs = [
        dict(C=c, weight=w, gate=g)
        for c, w, g in itertools.product(config["prior_C"], config["weights"], config["gates"])
    ]
    with exclusive_output(output) as out:
        (out / "models").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                support=support,
                query_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                additional_classifier_labels=0,
                new_backbone_encodings=0,
                source={
                    p: file_hash(p)
                    for p in [str(Path(__file__)), config_path, "src/fakeddit_v3/ambiguity.py"]
                },
            ),
        )
        for seed in base["seeds"]:
            ix = [lookup[k] for k in support[str(seed)]]
            v, t, y = train["v"][ix], train["t"][ix], train["labels"][ix]
            folds = np.arange(len(ix)) % config["folds"]
            specialist = weights(pair_source / "specialists" / f"seed_{seed}.npz")
            pair = pair_logits(specialist, dev["v"], dev["t"])
            for c in config["prior_C"]:
                prior_record = next(
                    r
                    for r in prior_runs
                    if r["seed"] == seed
                    and r["bank"] == config["bank"]
                    and r["C"] == c
                    and r["prior_strength"] == config["prior_strength"]
                )
                prior = weights(prior_source / "heads" / (prior_record["key"] + ".npz"))
                z = predict_affine(prior, raw)
                oof = np.zeros((len(ix), 6))
                for fold in range(config["folds"]):
                    held = folds == fold
                    model, _ = fit_prompt_prior(
                        v[~held], t[~held], y[~held], c, config["prior_strength"], image, title
                    )
                    oof[held] = predict_affine(model, probe_features(v[held], t[held], "vtr_raw"))
                ranked = np.sort(oof, axis=1)
                model = {
                    **specialist,
                    "median_oof_margin": np.asarray(np.median(ranked[:, -1] - ranked[:, -2])),
                }
                np.savez_compressed(
                    out / "models" / f"seed{seed}_C{c}.npz",
                    **{f"base_{k}": v for k, v in prior.items()},
                    **model,
                )
                for w, g in itertools.product(config["weights"], config["gates"]):
                    refined = refine_scores(z, pair, model, mode="top2", weight=w, gate=g)
                    key = f"C{c}_weight{w}_{g}_seed{seed}"
                    pred, old = refined.argmax(1), z.argmax(1)
                    records.append(
                        dict(
                            key=key,
                            seed=seed,
                            spec=dict(C=c, weight=w, gate=g),
                            metrics=metrics(dev["labels"], pred),
                            corrected=int(np.sum((old != dev["labels"]) & (pred == dev["labels"]))),
                            broken=int(np.sum((old == dev["labels"]) & (pred != dev["labels"]))),
                        )
                    )
                    scores[key] = refined
            print("COMPOSE seed", seed, "done", flush=True)
        summaries = []
        for spec in specs:
            group = [r for r in records if r["spec"] == spec]
            delta = [r["metrics"]["macro_f1"] - base_runs[r["seed"]]["metrics"]["macro_f1"] for r in group]
            drop = np.mean([base_runs[r["seed"]]["metrics"]["recall"] for r in group], 0) - np.mean(
                [r["metrics"]["recall"] for r in group], 0
            )
            summaries.append(
                dict(
                    spec=spec,
                    mean=float(np.mean([r["metrics"]["macro_f1"] for r in group])),
                    std=float(np.std([r["metrics"]["macro_f1"] for r in group], ddof=1)),
                    keys=[r["key"] for r in group],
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
    parser.add_argument("--config", default="configs/fakeddit_v3/composed_refinement_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output)
