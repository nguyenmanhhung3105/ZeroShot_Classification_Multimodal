"""Support-only binary decision policies, then matched-budget hierarchical six-way evaluation."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.binary_first import (
    decision_logits,
    fit_stage,
    fit_threshold,
    oof_stage,
    route_error_breakdown,
    two_stage,
)
from fakeddit_v3.block_heads import branch_contributions
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.legacy_fusion import blend_anchors
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def context(config_path):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"]:
        raise ValueError("Fixed dev-only binary-first protocol required")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        train["cohort"] != dev["cohort"]
        or train["backbone"] != dev["backbone"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Train/dev cohort, backbone or group overlap mismatch")
    for name in ["prepared", "baseline", "legacy_prompts"]:
        verify_files(cfg[name])
    locked = read_json(Path(cfg["prepared"]) / "plan.json")
    if locked["dev_ids"] != dev["ids"] or locked["cohort"] != dev["cohort"]:
        raise ValueError("Support/query order mismatch")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    ai, at = [unit(p[k].mean(1)) for k in ["image", "title"]]
    with np.load(Path(cfg["legacy_prompts"]) / "prototypes.npz", allow_pickle=False) as old:
        bi, bt = [unit(old[k][[1, 0]]) for k in ["binary_semantic", "binary_title"]]
    grouped = (group_anchors(ai), group_anchors(at))
    banks = dict(
        grouped_control=grouped,
        direct_binary=(bi, bt),
        direct_hybrid=tuple(blend_anchors(g, b, 0.5) for g, b in zip(grouped, (bi, bt), strict=True)),
    )
    return cfg, train, dev, locked, banks, (ai, at)


def few(config_path, output):
    cfg, train, dev, locked, banks, anchors = context(config_path)
    lookup = {k: i for i, k in enumerate(train["ids"])}
    q = probe_features(dev["v"], dev["t"], "vtr_raw")
    records, scores, predictions, oof_arrays, terms, policies, children = [], {}, {}, {}, {}, {}, {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                support=locked["support"],
                cohort=dev["cohort"],
                dev_ids=dev["ids"],
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                source={
                    str(p): file_hash(p)
                    for p in [
                        Path(__file__),
                        Path(config_path),
                        Path("src/fakeddit_v3/binary_first.py"),
                        Path("src/fakeddit_v3/block_heads.py"),
                    ]
                },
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

        def record(key, task, z, pred, **meta):
            if key in scores:
                raise ValueError("Duplicate binary-first run")
            scores[key], predictions[key] = z, pred
            y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            records.append(
                dict(
                    key=key,
                    task=task,
                    metrics=(metrics if task == "6way" else binary_metrics)(y, pred),
                    evidence_status="not_computed",
                    calibration_status="not_fitted",
                    **meta,
                )
            )

        with np.load(Path(cfg["baseline"]) / "scores.npz", allow_pickle=False) as baseline:
            for seed in cfg["seeds"]:
                z6 = baseline[f"few_6way_center_{seed}"]
                record(
                    f"flat6_{seed}",
                    "6way",
                    z6,
                    z6.argmax(1),
                    method="flat6_baseline",
                    budget="hierarchy384",
                    seed=seed,
                )
                ids6 = locked["support"]["6way"][str(seed)]
                ix6 = np.array([lookup[k] for k in ids6])
                fake = ix6[train["labels"][ix6] > 0]
                start = time.perf_counter()
                child = fit_stage(
                    train["v"][fake],
                    train["t"][fake],
                    train["labels"][fake] - 1,
                    cfg["subtype_C"],
                    anchors[0][1:],
                    anchors[1][1:],
                )
                child_fit = time.perf_counter() - start
                child_key = f"subtype_{seed}"
                np.savez_compressed(out / "heads" / (child_key + ".npz"), **child)
                child_z = predict_affine(child, q)
                children[seed] = {"flat6_conditional": z6[:, 1:], "fake_only": child_z}
                terms[child_key] = branch_contributions(child, dev["v"], dev["t"])
                for budget in cfg["budgets"]:
                    ids = locked["support"]["2way" if budget == "binary128" else "6way"][str(seed)]
                    ix = np.array([lookup[k] for k in ids])
                    y = (train["labels"][ix] > 0).astype(int)
                    groups = [train["group_ids"][i] for i in ix]
                    balance = budget == "hierarchy384_balanced"
                    for family in cfg["few_banks"]:
                        ai, at = banks[family]
                        name = f"{budget}_{family}_{seed}"
                        start = time.perf_counter()
                        oof, folds = oof_stage(
                            train["v"][ix],
                            train["t"][ix],
                            y,
                            groups,
                            seed,
                            cfg["root_C"],
                            ai,
                            at,
                            balance=balance,
                        )
                        model = fit_stage(
                            train["v"][ix], train["t"][ix], y, cfg["root_C"], ai, at, balance=balance
                        )
                        fit_seconds = time.perf_counter() - start
                        z = predict_affine(model, q)
                        if budget == "binary128" and family == "grouped_control":
                            expected = baseline[f"few_2way_center_{seed}"]
                            np.testing.assert_allclose(z, expected, atol=5e-4)
                            np.testing.assert_array_equal(z.argmax(1), expected.argmax(1))
                        path = out / "heads" / (name + ".npz")
                        np.savez_compressed(path, **model)
                        with np.load(path, allow_pickle=False) as saved:
                            np.testing.assert_array_equal(predict_affine(saved, q), z)
                        policy = fit_threshold(oof, y, target_prior=cfg["target_prior"])
                        policies[name] = dict(
                            **policy,
                            support_ids=ids,
                            support_labels=y.tolist(),
                            folds=folds.tolist(),
                            budget=budget,
                            family=family,
                            seed=seed,
                            balance=balance,
                            fit_seconds=fit_seconds,
                            artifact_bytes=path.stat().st_size,
                            child_support_ids=[train["ids"][i] for i in fake],
                            child_fit_seconds=child_fit,
                        )
                        oof_arrays[name] = oof
                        terms[name] = branch_contributions(model, dev["v"], dev["t"])
                        for rule in cfg["policies"]:
                            threshold = 0.0 if rule == "default" else policy["threshold"]
                            adjusted = decision_logits(z, threshold)
                            root_key = name + "_" + rule
                            record(
                                root_key,
                                "2way",
                                adjusted,
                                adjusted.argmax(1),
                                method="binary_root",
                                budget=budget,
                                seed=seed,
                                family=family,
                                policy=rule,
                                root_head=name,
                                threshold=threshold,
                                total_support=len(ids),
                            )
                            if budget == "binary128":
                                continue
                            for child_name, child_logits in children[seed].items():
                                result = two_stage(z, child_logits, threshold)
                                for routing in cfg["routing"]:
                                    key = root_key + "_" + child_name + "_" + routing
                                    pred = result["hard_pred"] if routing == "hard" else result["soft_pred"]
                                    record(
                                        key,
                                        "6way",
                                        result["joint_log_probabilities"],
                                        pred,
                                        method="two_stage",
                                        budget=budget,
                                        seed=seed,
                                        family=family,
                                        policy=rule,
                                        threshold=threshold,
                                        root_head=name,
                                        root_prediction=root_key,
                                        subtype=child_name,
                                        routing=routing,
                                        total_support=len(ids6),
                                        route_errors=route_error_breakdown(
                                            dev["labels"], result["binary_pred"], child_logits.argmax(1) + 1
                                        ),
                                        hard_decision_matches_binary=bool(
                                            np.array_equal(
                                                (result["hard_pred"] > 0).astype(int), result["binary_pred"]
                                            )
                                        ),
                                    )
                print("Binary-first completed seed", seed, "records", len(records), flush=True)
        write_json(out / "runs.json", records)
        write_json(out / "policies.json", policies)
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "predictions.npz", **predictions)
        np.savez_compressed(out / "support_oof.npz", **oof_arrays)
        np.savez_compressed(out / "branch_terms.npz", **terms)
        summary = []
        keys = sorted(
            {
                tuple(
                    r.get(k, "-")
                    for k in ["task", "method", "budget", "family", "policy", "subtype", "routing"]
                )
                for r in records
            }
        )
        for key in keys:
            rows = [
                r
                for r in records
                if tuple(
                    r.get(k, "-")
                    for k in ["task", "method", "budget", "family", "policy", "subtype", "routing"]
                )
                == key
            ]
            summary.append(
                dict(
                    zip(
                        ["task", "method", "budget", "family", "policy", "subtype", "routing"],
                        key,
                        strict=True,
                    ),
                    macro_f1_mean=float(np.mean([r["metrics"]["macro_f1"] for r in rows])),
                    macro_f1_std=float(np.std([r["metrics"]["macro_f1"] for r in rows], ddof=1)),
                    accuracy_mean=float(np.mean([r["metrics"]["accuracy"] for r in rows])),
                    recall_mean=np.mean([r["metrics"]["recall"] for r in rows], axis=0).tolist(),
                    keys=[r["key"] for r in rows],
                )
            )
        write_json(out / "summary.json", summary)
        write_json(
            out / "status.json",
            dict(
                status="complete",
                head_fits=len(policies) + len(cfg["seeds"]),
                oof_fold_fits=len(policies) * 4,
                records=len(records),
                test_opened=False,
                automatic_promotion=False,
            ),
        )
        seal_files(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fakeddit_v3/binary_first_v1.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        few(args.config, args.output)
