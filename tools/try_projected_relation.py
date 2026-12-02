"""Strict zero-shot class-conditioned pair geometry and matched dev-only controls."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.pair_structure import projected_pair_scores
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def context(config_path):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if (
        cfg["test_enabled"] is not False
        or cfg["tasks"] != ["2way", "6way"]
        or cfg["permutation_seeds"] != ref["seeds"]
    ):
        raise ValueError("Locked dev-only two-task zero-shot protocol required")
    study = Path(ref["study"])
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if dev["cohort"] != ref["cohort"]:
        raise ValueError("Cohort mismatch")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for k in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]:
        if encoder[k] != proto["metadata"]["identity"]["encoder"][k]:
            raise ValueError("Prompt/query encoder mismatch: " + k)
    verify_files(cfg["baseline"])
    if read_json(Path(cfg["baseline"]) / "truth.json")["ids"] != dev["ids"]:
        raise ValueError("Baseline sample order mismatch")
    anchors = tuple(unit(proto[k].mean(1)) for k in ["image", "title"])
    return cfg, dev, anchors


def execute(config_path, output):
    cfg, dev, anchors = context(config_path)
    records, scores, contributions, interventions, interaction, validity = {}, {}, {}, {}, [], {}
    orders = {str(s): derangement(dev["group_ids"], s) for s in cfg["permutation_seeds"]}
    with exclusive_output(output) as out:
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                cohort=dev["cohort"],
                fingerprint=dev["fingerprint"],
                ids=dev["ids"],
                test_opened=False,
                train_accessed=False,
                labels_used_for_fit=False,
                new_encodings=0,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/pair_structure.py")]
                },
                interpretation="Fixed geometry, not entailment. Metrics only on original pairs. Shuffled relation terms are internal interventions.",
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=(dev["labels"] > 0).astype(int).tolist(),
            ),
        )
        np.savez_compressed(out / "permutations.npz", **orders)

        def record(key, task, z, parts, **meta):
            if key in scores:
                raise ValueError("Duplicate key")
            truth = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            fn = metrics if task == "6way" else binary_metrics
            np.testing.assert_allclose(parts.sum(1), z, atol=1e-12)
            scores[key], contributions[key] = z, parts
            records[key] = dict(
                key=key,
                task=task,
                metrics=fn(truth, z.argmax(1)),
                calibration_status="not_fitted",
                evidence_status="not_computed",
                **meta,
            )

        for task in cfg["tasks"]:
            a, b = anchors if task == "6way" else tuple(map(group_anchors, anchors))
            baseline = projected_pair_scores(
                dev["v"], dev["t"], a, b, relation_weight=0, image_weight=cfg["image_weight"]
            )
            with np.load(Path(cfg["baseline"]) / "scores.npz", allow_pickle=False) as old:
                np.testing.assert_allclose(baseline["scores"], old[f"zero_{task}_center"], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(
                    baseline["scores"].argmax(1), old[f"zero_{task}_center"].argmax(1)
                )
            record(
                f"{task}_baseline",
                task,
                baseline["scores"],
                baseline["contributions"],
                method="baseline",
                weight=0.0,
            )
            for weight in cfg["relation_weights"]:
                for mode in cfg["modes"]:
                    key = f"{task}_{mode}_w{weight}"
                    started = time.perf_counter()
                    result = projected_pair_scores(
                        dev["v"],
                        dev["t"],
                        a,
                        b,
                        relation_weight=weight,
                        image_weight=cfg["image_weight"],
                        mode=mode,
                    )
                    latency = time.perf_counter() - started
                    record(
                        key,
                        task,
                        result["scores"],
                        result["contributions"],
                        method=mode,
                        weight=weight,
                        inference_seconds=latency,
                        invalid_projection_cells=int((~result["valid"]).sum()),
                    )
                    validity[key] = result["valid"]
                    if mode == "shared_cosine_control":
                        np.testing.assert_array_equal(
                            result["scores"].argmax(1), baseline["scores"].argmax(1)
                        )
                    for seed, ix in orders.items():
                        z11 = result["scores"]
                        z12 = projected_pair_scores(
                            dev["v"],
                            dev["t"][ix],
                            a,
                            b,
                            relation_weight=weight,
                            image_weight=cfg["image_weight"],
                            mode=mode,
                        )["scores"]
                        z21 = projected_pair_scores(
                            dev["v"][ix],
                            dev["t"],
                            a,
                            b,
                            relation_weight=weight,
                            image_weight=cfg["image_weight"],
                            mode=mode,
                        )["scores"]
                        delta = z11 - z12 - z21 + z11[ix]
                        class_delta = delta - delta.mean(1, keepdims=True)
                        target = z11.argmax(1)
                        mask = z11.copy()
                        mask[np.arange(len(mask)), target] = -np.inf
                        rival = mask.argmax(1)
                        margin = delta[np.arange(len(delta)), target] - delta[np.arange(len(delta)), rival]
                        k = key + "_seed" + seed
                        interventions[k + "_four_pair"] = delta
                        interactions = dict(
                            key=key,
                            permutation_seed=int(seed),
                            class_discriminative_mean_abs=float(np.abs(class_delta).mean()),
                            fixed_target_margin_interaction_mean_abs=float(np.abs(margin).mean()),
                            title_swap_prediction_change=float(np.mean(z12.argmax(1) != target)),
                            swapped_pair_metrics=None,
                        )
                        interaction.append(interactions)
                        if mode == "shared_cosine_control":
                            np.testing.assert_allclose(class_delta, 0, atol=1e-12)
                        if mode == "class_conditioned":
                            parts = result["contributions"].copy()
                            parts[:, 2] = parts[ix, 2]
                            record(
                                key + "_shuffled_relation_seed" + seed,
                                task,
                                parts.sum(1),
                                parts,
                                method="shuffled_relation_control",
                                weight=weight,
                                permutation_seed=int(seed),
                            )
            print("Completed", task, flush=True)
        comparison = []
        for task in cfg["tasks"]:
            baseline = records[f"{task}_baseline"]["metrics"]
            for weight in cfg["relation_weights"]:
                candidate = records[f"{task}_class_conditioned_w{weight}"]["metrics"]
                wrong = records[f"{task}_permuted_classes_control_w{weight}"]["metrics"]
                shuffled = [
                    records[f"{task}_class_conditioned_w{weight}_shuffled_relation_seed{s}"]["metrics"][
                        "macro_f1"
                    ]
                    for s in cfg["permutation_seeds"]
                ]
                gain = candidate["macro_f1"] - baseline["macro_f1"]
                recall_delta = np.array(candidate["recall"]) - baseline["recall"]
                wins = sum(candidate["macro_f1"] > s for s in shuffled)
                rule = cfg["promotion"]
                passed = (
                    gain >= rule["minimum_macro_f1_gain"]
                    and min(recall_delta) >= -rule["maximum_recall_drop"]
                    and wins >= rule["required_shuffle_wins"]
                    and candidate["macro_f1"] > wrong["macro_f1"]
                )
                comparison.append(
                    dict(
                        task=task,
                        weight=weight,
                        macro_f1=candidate["macro_f1"],
                        gain=gain,
                        recall_delta=recall_delta.tolist(),
                        shuffled_relation_f1_mean=float(np.mean(shuffled)),
                        shuffle_wins=int(wins),
                        permuted_classes_macro_f1=wrong["macro_f1"],
                        screen_passed=bool(passed),
                        promoted=False,
                    )
                )
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "contributions.npz", **contributions)
        np.savez_compressed(out / "interactions.npz", **interventions)
        np.savez_compressed(out / "validity.npz", **validity)
        write_json(out / "runs.json", list(records.values()))
        write_json(out / "interaction_summary.json", interaction)
        write_json(out / "comparison.json", comparison)
        seal_files(out)
    return comparison


def review(output):
    output = Path(output)
    verify_files(output)
    plan = read_json(output / "plan.json")
    cfg = plan["config"]
    ref = read_json(cfg["reference_config"])
    study = Path(ref["study"])
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if dev["ids"] != plan["ids"] or dev["fingerprint"] != plan["fingerprint"]:
        raise ValueError("Review query mismatch")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    anchors = tuple(unit(proto[k].mean(1)) for k in ["image", "title"])
    runs = read_json(output / "runs.json")
    with (
        np.load(output / "scores.npz", allow_pickle=False) as saved,
        np.load(output / "contributions.npz", allow_pickle=False) as terms,
        np.load(output / "permutations.npz", allow_pickle=False) as permutations,
    ):
        for row in runs:
            task = row["task"]
            mode = row["method"]
            a, b = anchors if task == "6way" else tuple(map(group_anchors, anchors))
            m = mode if mode not in {"baseline", "shuffled_relation_control"} else "class_conditioned"
            result = projected_pair_scores(
                dev["v"],
                dev["t"],
                a,
                b,
                relation_weight=row["weight"],
                image_weight=cfg["image_weight"],
                mode=m,
            )
            parts = result["contributions"].copy()
            if mode == "shuffled_relation_control":
                ix = permutations[str(row["permutation_seed"])]
                parts[:, 2] = parts[ix, 2]
            np.testing.assert_allclose(parts, terms[row["key"]], atol=1e-12)
            np.testing.assert_allclose(parts.sum(1), saved[row["key"]], atol=1e-12)
            y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            if (metrics if task == "6way" else binary_metrics)(y, saved[row["key"]].argmax(1)) != row[
                "metrics"
            ]:
                raise ValueError("Metric replay failed")
    audits = read_json(output / "interaction_summary.json")
    by_key = {row["key"]: row for row in runs}
    with (
        np.load(output / "scores.npz", allow_pickle=False) as scores,
        np.load(output / "interactions.npz", allow_pickle=False) as stored,
        np.load(output / "permutations.npz", allow_pickle=False) as permutations,
    ):
        for audit in audits:
            row = by_key[audit["key"]]
            a, b = anchors if row["task"] == "6way" else tuple(map(group_anchors, anchors))
            ix = permutations[str(audit["permutation_seed"])]
            np.testing.assert_array_equal(np.sort(ix), np.arange(len(dev["ids"])))
            if any(dev["group_ids"][i] == dev["group_ids"][j] for i, j in enumerate(ix)):
                raise ValueError("Group-preserving permutation is not a valid crossed control")

            def predictor(v, t, a=a, b=b, row=row):
                return projected_pair_scores(
                    v,
                    t,
                    a,
                    b,
                    relation_weight=row["weight"],
                    image_weight=cfg["image_weight"],
                    mode=row["method"],
                )["scores"]

            z = scores[row["key"]]
            delta = z - predictor(dev["v"], dev["t"][ix]) - predictor(dev["v"][ix], dev["t"]) + z[ix]
            np.testing.assert_allclose(
                delta,
                stored[audit["key"] + "_seed" + str(audit["permutation_seed"]) + "_four_pair"],
                atol=1e-12,
            )
            value = float(np.abs(delta - delta.mean(1, keepdims=True)).mean())
            np.testing.assert_allclose(value, audit["class_discriminative_mean_abs"], atol=1e-12)
    for row in read_json(output / "comparison.json"):
        task, weight = row["task"], row["weight"]
        candidate = by_key[f"{task}_class_conditioned_w{weight}"]["metrics"]
        baseline = by_key[f"{task}_baseline"]["metrics"]
        np.testing.assert_allclose(row["macro_f1"], candidate["macro_f1"], atol=1e-12)
        np.testing.assert_allclose(row["gain"], candidate["macro_f1"] - baseline["macro_f1"], atol=1e-12)
        np.testing.assert_allclose(
            row["recall_delta"], np.array(candidate["recall"]) - baseline["recall"], atol=1e-12
        )
    return dict(
        replayed_runs=len(runs),
        branch_sums_verified=True,
        interaction_replays=len(audits),
        test_opened=False,
        train_accessed=False,
        status="pass",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fakeddit_v3/projected_relation_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        print(review(args.output) if args.review else execute(args.config, args.output))
