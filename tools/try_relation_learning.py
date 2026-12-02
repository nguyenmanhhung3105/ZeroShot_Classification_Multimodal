"""Controlled support-only learned interactions and unlabeled relation-geometry graphs."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, group_anchors
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.common import (
    digest,
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.consistency import oof_predictions
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph, restore_graph
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.learned_relation import fit_residual, predict_combined, residual_state, restore_residual
from fakeddit_v3.relations import derangement, fit_relation_geometry, relation_geometry
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def grouped_folds(labels, groups, seed, count):
    y = np.asarray(labels)
    assignment = {}
    for label in np.unique(y):
        keys = sorted(
            set(g for g, c in zip(groups, y, strict=True) if c == label),
            key=lambda g: digest(["residual-oof", seed, g]),
        )
        if len(keys) < count:
            raise ValueError("Insufficient support groups for OOF")
        for i, g in enumerate(keys):
            if g in assignment:
                raise ValueError("Conflicting support group labels")
            assignment[g] = i % count
    return np.array([assignment[g] for g in groups])


def context(config_path):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    study = Path(ref["study"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"]:
        raise ValueError("Locked dev-only experiment required")
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if train["cohort"] != dev["cohort"] or set(train["group_ids"]) & set(dev["group_ids"]):
        raise ValueError("Train/query overlap or cohort mismatch")
    p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    anchor = [unit(p[k].mean(1)) for k in ["image", "title"]]
    return cfg, ref, train, dev, anchor


def plan(config_path, cfg, train, dev, phase):
    return dict(
        config=cfg,
        phase=phase,
        cohort=dev["cohort"],
        train_ids=train["ids"],
        dev_ids=dev["ids"],
        train_fingerprint=train["fingerprint"],
        dev_fingerprint=dev["fingerprint"],
        test_opened=False,
        new_backbone_encodings=0,
        source={
            str(p): file_hash(p)
            for p in [
                Path(__file__),
                Path(config_path),
                Path("src/fakeddit_v3/learned_relation.py"),
                Path("src/fakeddit_v3/graph_reference.py"),
            ]
        },
    )


def truth(dev):
    return dict(
        ids=dev["ids"],
        labels_6way=dev["labels"].tolist(),
        labels_2way=(dev["labels"] > 0).astype(int).tolist(),
    )


def few(config_path, output):
    cfg, ref, train, dev, anchors = context(config_path)
    torch.set_num_threads(4)
    native = Path(cfg["native_plan"])
    baseline = Path(cfg["baseline"])
    verify_files(native)
    verify_files(baseline)
    oldplan = read_json(native / "plan.json")
    if oldplan["dev_ids"] != dev["ids"] or read_json(baseline / "truth.json")["ids"] != dev["ids"]:
        raise ValueError("Frozen support/query mismatch")
    index = {k: i for i, k in enumerate(train["ids"])}
    raw = probe_features(dev["v"], dev["t"], "vtr_raw")
    scores, specs, training = {}, {}, {}
    records = []
    with exclusive_output(output) as out:
        (out / "base").mkdir()
        (out / "residuals").mkdir()
        write_json(
            out / "plan.json", {**plan(config_path, cfg, train, dev, "few"), "support": oldplan["support"]}
        )
        write_json(out / "truth.json", truth(dev))
        for task in cfg["tasks"]:
            metric = metrics if task == "6way" else binary_metrics
            y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            all_y = train["labels"] if task == "6way" else (train["labels"] > 0).astype(int)
            ai, at = anchors if task == "6way" else map(group_anchors, anchors)
            for seed in cfg["seeds"]:
                ids = oldplan["support"][task][str(seed)]
                ix = [index[k] for k in ids]
                v, t, sy = train["v"][ix], train["t"][ix], all_y[ix]
                groups = [train["group_ids"][i] for i in ix]
                folds = grouped_folds(sy, groups, seed, cfg["folds"])
                oof = oof_predictions(v, t, sy, folds, ai, at, cfg["C"][task])
                base = fit_semantic_covariance(v, t, sy, cfg["C"][task], ai, at)
                base_z = predict_affine(base, raw)
                with np.load(baseline / "scores.npz", allow_pickle=False) as saved:
                    np.testing.assert_allclose(base_z, saved[f"few_{task}_center_{seed}"], atol=5e-4)
                    np.testing.assert_array_equal(
                        base_z.argmax(1), saved[f"few_{task}_center_{seed}"].argmax(1)
                    )
                base_key = f"baseline_{task}_{seed}"
                scores[base_key] = base_z
                records.append(
                    dict(
                        key=base_key,
                        task=task,
                        method="baseline",
                        seed=seed,
                        metrics=metric(y, base_z.argmax(1)),
                    )
                )
                np.savez_compressed(out / "base" / (f"{task}_{seed}.npz"), **base)
                training[f"{task}_{seed}"] = dict(
                    ids=ids,
                    folds=folds.tolist(),
                    oof_logits=oof.tolist(),
                    resubstitution_logits=predict_affine(base, probe_features(v, t, "vtr_raw")).tolist(),
                )
                permutation = derangement(groups, seed)
                for method in cfg["few_modes"]:
                    teacher = (
                        predict_affine(base, probe_features(v, t, "vtr_raw"))
                        if method == "bilinear_resubstitution_control"
                        else oof
                    )
                    kind = "additive_square" if method == "additive_square_oof" else "bilinear"
                    for reg in cfg["regularization"]:
                        started = time.perf_counter()
                        residual = fit_residual(
                            v,
                            t,
                            sy,
                            teacher,
                            seed,
                            kind=kind,
                            regularization=reg,
                            rank=cfg["rank"],
                            epochs=cfg["epochs"],
                            lr=cfg["lr"],
                            relation_permutation=permutation if method == "shuffled_bilinear_oof" else None,
                        )
                        fit_seconds = time.perf_counter() - started
                        parameters = sum(p.numel() for p in residual.parameters())
                        if parameters > cfg["maximum_residual_parameters"]:
                            raise ValueError("Residual exceeds declared parameter budget")
                        start = time.perf_counter()
                        z = predict_combined(base, residual, dev["v"], dev["t"])["logits"]
                        latency = time.perf_counter() - start
                        key = f"{task}_{method}_reg{reg}_seed{seed}"
                        spec = dict(dim=v.shape[1], classes=len(np.unique(sy)), rank=cfg["rank"], kind=kind)
                        target = out / "residuals" / (key + ".npz")
                        np.savez_compressed(target, **residual_state(residual))
                        with np.load(target, allow_pickle=False) as state:
                            loaded = restore_residual(spec, state)
                            np.testing.assert_array_equal(
                                predict_combined(base, loaded, dev["v"], dev["t"])["logits"], z
                            )
                        scores[key] = z
                        specs[key] = spec
                        records.append(
                            dict(
                                key=key,
                                task=task,
                                method=method,
                                seed=seed,
                                regularization=reg,
                                support_ids=ids,
                                parameter_count=parameters,
                                fit_seconds=fit_seconds,
                                inference_seconds=latency,
                                artifact_bytes=target.stat().st_size,
                                metrics=metric(y, z.argmax(1)),
                                evidence_status="not_computed",
                                calibration_status="not_fitted",
                            )
                        )
                print("Relation residual completed", task, seed, flush=True)
        write_json(out / "runs.json", records)
        write_json(out / "residual_specs.json", specs)
        write_json(out / "support_training.json", training)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)


def graph(config_path, output):
    cfg, ref, train, dev, anchors = context(config_path)
    baseline = Path(cfg["graph_baseline"])
    verify_files(baseline)
    if read_json(baseline / "truth.json")["ids"] != dev["ids"]:
        raise ValueError("Graph query mismatch")
    geometry = fit_relation_geometry(train["v"], train["t"])
    rt = relation_geometry(train["v"], train["t"], geometry)
    rq = relation_geometry(dev["v"], dev["t"], geometry)
    x = np.concatenate([np.sqrt(0.75) * train["v"], np.sqrt(0.25) * train["t"]], 1)
    q = np.concatenate([np.sqrt(0.75) * dev["v"], np.sqrt(0.25) * dev["t"]], 1)
    permutation = derangement(train["group_ids"], 433)
    runs, scores = [], {}
    with exclusive_output(output) as out:
        (out / "graphs").mkdir()
        write_json(
            out / "plan.json",
            {
                **plan(config_path, cfg, train, dev, "graph"),
                "relation_permutation": permutation.tolist(),
                "train_labels_used": False,
            },
        )
        write_json(out / "truth.json", truth(dev))
        np.savez_compressed(out / "geometry.npz", **geometry)
        for task in cfg["tasks"]:
            ai, at = anchors if task == "6way" else map(group_anchors, anchors)
            a = np.concatenate([np.sqrt(0.75) * ai, np.sqrt(0.25) * at], 1)
            train_aff = np.asarray(x, dtype=float) @ np.asarray(a, dtype=float).T
            query_aff = np.asarray(q, dtype=float) @ np.asarray(a, dtype=float).T
            metric = metrics if task == "6way" else binary_metrics
            y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
            for weight in [0.0, *cfg["relation_graph_weights"]]:
                for mode in ["paired"] if weight == 0 else cfg["graph_modes"]:
                    r = rt if mode == "paired" else rt[permutation]
                    xx = (
                        x
                        if weight == 0
                        else unit(np.concatenate([np.sqrt(1 - weight) * x, np.sqrt(weight) * r], 1))
                    )
                    qq = (
                        q
                        if weight == 0
                        else unit(np.concatenate([np.sqrt(1 - weight) * q, np.sqrt(weight) * rq], 1))
                    )
                    start = time.perf_counter()
                    model = fit_graph(
                        xx, a, k=cfg["k"], gamma=cfg["gamma"], alpha=cfg["alpha"], class_affinities=train_aff
                    )
                    fit_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    z = predict_graph(model, qq, class_affinities=query_aff)
                    latency = time.perf_counter() - start
                    key = f"{task}_{mode}_weight{weight}"
                    if weight == 0:
                        with np.load(baseline / "scores.npz", allow_pickle=False) as old:
                            np.testing.assert_allclose(z, old[f"meta_{task}_paired_vt"], atol=1e-12)
                    target = out / "graphs" / (key + ".npz")
                    np.savez_compressed(target, **pack_graph(model))
                    with np.load(target, allow_pickle=False) as saved:
                        np.testing.assert_array_equal(
                            predict_graph(restore_graph(saved, xx), qq, class_affinities=query_aff), z
                        )
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            task=task,
                            mode=mode,
                            relation_weight=weight,
                            metrics=metric(y, z.argmax(1)),
                            fit_seconds=fit_seconds,
                            inference_seconds=latency,
                            artifact_bytes=target.stat().st_size,
                            train_labels_used=False,
                            regime="unlabeled_target_domain_adaptation",
                            class_affinities_unchanged=True,
                        )
                    )
                    print("Relation graph", key, runs[-1]["metrics"]["macro_f1"], flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", runs)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/relation_learning_v1.json")
    p.add_argument("--stage", choices=["few", "graph"], required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with threadpool_limits(limits=4):
        if a.stage == "few":
            few(a.config, a.output)
        else:
            graph(a.config, a.output)
