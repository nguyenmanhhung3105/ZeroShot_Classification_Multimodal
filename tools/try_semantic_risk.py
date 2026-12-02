"""Prompt-only discriminative readouts and independently trained structured task objectives."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics
from fakeddit_v3.block_heads import fit_shared_covariance
from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.semantic_risk import branch_shapley, cv_readout, fit_risk, mixture_logits
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(config_path, phase, output):
    config = read_json(config_path)
    reference = read_json(config["reference_config"])
    if config["test_enabled"] is not False or config["seeds"] != reference["seeds"]:
        raise ValueError("Locked dev-only study required")
    study = Path(reference["study"])
    dev = feature_block(reference["dataset"], study / "dev_cache", "dev", role="dev_model")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    raw = probe_features(dev["v"], dev["t"], "vtr_raw")
    anchors = [unit(proto[k].mean(1)) for k in ["image", "title"]]
    source = Path(config["six_source"] if phase == "six" else config.get("two_source", config.get("source")))
    verify_files(source)
    if phase == "six":
        frozen = read_json(source / "frozen_candidate.json")
        support = frozen["support"]
        if (
            frozen["cohort"] != dev["cohort"]
            or read_json(source / "query_ids.json")["dev_model"] != dev["ids"]
        ):
            raise ValueError("Six-way identity changed")
    else:
        identity = read_json(source / "identity.json")
        support = identity["task2_support"]
        if identity["cohort"] != dev["cohort"] or identity["query_ids"] != dev["ids"]:
            raise ValueError("Two-way identity changed")
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "plan.json",
            dict(
                config=config,
                phase=phase,
                support=None if phase == "zero" else support,
                query_ids=dev["ids"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_backbone_encodings=0,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/semantic_risk.py")]
                },
            ),
        )
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=binary_labels(dev["labels"]).tolist(),
            ),
        )
        if phase == "zero":
            scores, records, cv = {}, [], {}
            for task in ["2way", "6way"]:
                y = np.repeat(np.arange(6), proto["image"].shape[1])
                y = binary_labels(y) if task == "2way" else y
                truth = binary_labels(dev["labels"]) if task == "2way" else dev["labels"]
                metric = binary_metrics if task == "2way" else metrics
                modality = []
                for name, query in [("image", dev["v"]), ("title", dev["t"])]:
                    model, diagnostic = cv_readout(proto[name].reshape(len(y), -1), y, config["zero_ridge"])
                    np.savez_compressed(out / "heads" / f"{task}_{name}.npz", **model)
                    cv[f"{task}_{name}"] = diagnostic
                    modality.append(predict_affine(model, query))
                for name, z in [
                    ("image", modality[0]),
                    ("title", modality[1]),
                    ("weighted_vt", 0.75 * modality[0] + 0.25 * modality[1]),
                ]:
                    key = f"{task}_{name}"
                    scores[key] = z
                    records.append(dict(key=key, task=task, method=name, metrics=metric(truth, z.argmax(1))))
            write_json(out / "prompt_cv.json", cv)
            write_json(out / "runs.json", records)
            np.savez_compressed(out / "scores.npz", **scores)
            seal_files(out)
            print([(r["key"], r["metrics"]["macro_f1"]) for r in records], flush=True)
            return
        train = feature_block(reference["dataset"], study / "train_cache", "train")
        if (
            train["cohort"] != dev["cohort"]
            or train["backbone"] != dev["backbone"]
            or set(train["group_ids"]) & set(dev["group_ids"])
        ):
            raise ValueError("Train/dev identity changed")
        lookup = {k: i for i, k in enumerate(train["ids"])}
        task = "6way" if phase == "six" else "2way"
        metric = metrics if phase == "six" else binary_metrics
        truth = dev["labels"] if phase == "six" else binary_labels(dev["labels"])
        if phase == "six":
            specifications = [dict(C=100, auxiliary=0, strength=30, mode="baseline")]
            specifications += [
                dict(C=c, auxiliary=a, strength=30, mode="structured")
                for c in config["six_C"]
                for a in config["six_binary_aux_weight"]
            ]
        elif phase == "taxonomy":
            specifications = [
                dict(C=c, auxiliary=a, strength=30, mode=m)
                for m in config["modes"]
                for c in config["C"]
                for a in config["auxiliary"]
            ]
        else:
            specifications = [
                dict(C=c, auxiliary=0, strength=s, mode=m)
                for m in config["two_prior_modes"]
                for c in config["two_C"]
                for s in config["two_prior_strength"]
            ]
        records, scores = [], {}
        for spec in specifications:
            for seed in config["seeds"]:
                ix = [lookup[k] for k in support[str(seed)]]
                v, t = train["v"][ix], train["t"][ix]
                y = train["labels"][ix] if phase == "six" else binary_labels(train["labels"][ix])
                fine = None
                if phase == "taxonomy":
                    fine = train["labels"][ix].copy()
                    if spec["mode"] == "shuffled_fake_subtype_control":
                        rng = np.random.default_rng(config["shuffle_seed"] + seed)
                        fine[fine > 0] = rng.permutation(fine[fine > 0])
                image, title = [a.copy() for a in anchors]
                if spec["mode"] == "identical_fake_control":
                    for a in [image, title]:
                        a[1:] = unit(a[1:].mean(0, keepdims=True))
                elif spec["mode"] == "random_fake_control":
                    rng = np.random.default_rng(config["random_prior_seed"])
                    for a in [image, title]:
                        a[1:] = unit(rng.normal(size=a[1:].shape))
                start = time.perf_counter()
                model, diagnostic = fit_risk(
                    v,
                    t,
                    y,
                    spec["C"],
                    image,
                    title,
                    task=task,
                    strength=spec["strength"],
                    auxiliary=spec["auxiliary"],
                    fine_labels=fine,
                )
                elapsed = time.perf_counter() - start
                if phase == "six":
                    x = probe_features(v, t, "vtr_raw")
                    b = fit_shared_covariance(v, t, y, 0.7, "block_rms_relation_half")
                    alignment = predict_affine(model, x).std(1).mean() / max(
                        float(predict_affine(b, x).std(1).mean()), 1e-6
                    )
                    model = dict(
                        weight=0.9 * model["weight"] + 0.1 * alignment * b["weight"],
                        bias=0.9 * model["bias"] + 0.1 * alignment * b["bias"],
                        classes=model["classes"],
                    )
                key = f"{task}_{spec['mode']}_C{spec['C']}_aux{spec['auxiliary']}_prior{spec['strength']}_seed{seed}"
                latent = predict_affine(model, raw)
                z = latent if phase == "six" else mixture_logits(latent)
                if spec["mode"] == "baseline":
                    with np.load(source / "scores.npz", allow_pickle=False) as saved:
                        np.testing.assert_allclose(z, saved[f"dev_model_{seed}"], atol=5e-4)
                        np.testing.assert_array_equal(z.argmax(1), saved[f"dev_model_{seed}"].argmax(1))
                np.savez_compressed(out / "heads" / (key + ".npz"), **model)
                with np.load(out / "heads" / (key + ".npz"), allow_pickle=False) as loaded:
                    replay = predict_affine(loaded, raw)
                    replay = replay if phase == "six" else mixture_logits(replay)
                    np.testing.assert_array_equal(replay, z)
                record = dict(
                    key=key,
                    spec=spec,
                    seed=seed,
                    metrics=metric(truth, z.argmax(1)),
                    fit_seconds=elapsed,
                    diagnostic=diagnostic,
                    parameter_count=int(model["weight"].size + model["bias"].size),
                    prediction_target=task,
                    fine_grained_target_labels_used=phase in {"six", "taxonomy"},
                )
                if phase == "two":
                    shapley = branch_shapley(model, dev["v"][:5], dev["t"][:5])
                    record["branch_accounting_error"] = float(
                        np.abs(
                            shapley["baseline_margin"] + shapley["contributions"].sum(1) - shapley["margin"]
                        ).max()
                    )
                records.append(record)
                scores[key] = z
            print(
                task,
                spec,
                "meanF1",
                np.mean([r["metrics"]["macro_f1"] for r in records if r["spec"] == spec]),
                flush=True,
            )
        write_json(out / "runs.json", records)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/semantic_risk_v1.json")
    p.add_argument("--phase", choices=["zero", "six", "two", "taxonomy"], required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.phase, args.output)
