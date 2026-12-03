"""Locked final dev/test run. Test reader exists only in this explicit final executor."""

import json
import time
from pathlib import Path

import numpy as np
from calibrate_train_selected import confidence, risk
from PIL import Image
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.common import file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import MetaCLIPEncoder
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine


def restore(spec, arrays):
    if isinstance(spec, list):
        return [restore(v, arrays) for v in spec]
    if not isinstance(spec, dict):
        return spec
    if "__array__" in spec:
        return arrays[spec["__array__"]]
    if "__class__" in spec:
        import importlib

        module, name = spec["__class__"].rsplit(".", 1)
        if module not in ["fakeddit_v3.zero_context", "fakeddit_v3.refined_head", "fakeddit_v3.zero_demo"]:
            raise ValueError("Unexpected frozen scorer class")
        obj = getattr(importlib.import_module(module), name).__new__(
            getattr(importlib.import_module(module), name)
        )
        obj.__dict__.update({k: restore(v, arrays) for k, v in spec["attributes"].items()})
        return obj
    return {k: restore(v, arrays) for k, v in spec.items()}


def execute(runtime, output):
    cfg = read_json("final_plan.json")
    dataset = Path("dataset")
    m = read_json(dataset / "manifest.json")
    assert m["cohort_fingerprint"] == cfg["cohort"]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "plan.json", cfg)
    enc = MetaCLIPEncoder(read_json(runtime), device="cuda")
    with np.load("frozen_zero.npz") as arrays:
        zero = restore(read_json("frozen_zero.json"), arrays)
    prior = np.load("prior.npz")
    ai, at = prior["image"], prior["title"]
    records = []
    calibrations = {}
    models = {}

    def encode(split):
        # Input metadata/labels stay separate from the encoder interface.
        for name, h in m["split_files"][split].items():
            assert file_hash(dataset / split / name) == h
        rows = [json.loads(line) for line in (dataset / split / "samples.jsonl").open()]
        labels = [json.loads(line) for line in (dataset / split / "labels.jsonl").open()]
        assert [r["id"] for r in rows] == [r["id"] for r in labels] and len(rows) == 3000
        vs = []
        ts = []
        start = time.perf_counter()
        for i in range(0, len(rows), cfg["batch_size"]):
            batch = rows[i : i + cfg["batch_size"]]
            images = []
            try:
                for r in batch:
                    path = dataset / r["image_relative"]
                    assert file_hash(path) == r["image_sha256"]
                    image = Image.open(path)
                    image.load()
                    images.append(image)
                vs.append(enc.encode_images(images))
                ts.append(enc.encode_texts([r["text"] for r in batch]))
            finally:
                for image in images:
                    image.close()
            if i % 100 == 0:
                print("[ENCODE]", split, i, len(rows), flush=True)
        block = dict(
            v=np.concatenate(vs),
            t=np.concatenate(ts),
            labels=np.array([r["label"] for r in labels]),
            ids=[r["id"] for r in rows],
        )
        np.savez_compressed(
            out / f"{split}_features.npz", v=block["v"], t=block["t"], ids=np.array(block["ids"])
        )
        write_json(
            out / f"{split}_feature_identity.json",
            dict(
                cohort=cfg["cohort"],
                ordered_inputs=[
                    dict(id=r["id"], text_sha256=r["text_sha256"], image_sha256=r["image_sha256"])
                    for r in rows
                ],
                encoder=enc.metadata,
                seconds=time.perf_counter() - start,
            ),
        )
        return block

    train = encode("train")
    index = {k: i for i, k in enumerate(train["ids"])}
    reserved = set(k for ids in cfg["support"].values() for k in ids)
    for ids in cfg["roles"].values():
        assert not reserved & set(ids)
        reserved.update(ids)

    def y(block, task):
        return binary_labels(block["labels"]) if task == "2way" else block["labels"]

    def predict(method, task, seed, block):
        if method == "zero_shot":
            return zero[task].predict_batch(block["v"], block["t"], grouping_seed=seed)["logits"]
        return predict_affine(models[(task, seed)], probe_features(block["v"], block["t"], "vtr_raw"))

    for task in ["2way", "6way"]:
        for seed in cfg["seeds"]:
            ix = np.array([index[k] for k in cfg["support"][str(seed)]])
            assert np.array_equal(np.bincount(train["labels"][ix], minlength=6), [64] * 6)
            anchors = (group_anchors(ai), group_anchors(at)) if task == "2way" else (ai, at)
            start = time.perf_counter()
            models[(task, seed)] = fit_stage(
                train["v"][ix],
                train["t"][ix],
                y(train, task)[ix],
                1 if task == "2way" else 10,
                *anchors,
                balance=task == "2way",
            )
            np.savez_compressed(out / f"head_{task}_{seed}.npz", **models[(task, seed)])
            print("[HEAD]", task, seed, time.perf_counter() - start, flush=True)
    for method in ["zero_shot", "few_shot"]:
        for task in ["2way", "6way"]:
            for seed in cfg["seeds"]:
                z = {}
                truth = {}
                for role in ["cal_fit", "cal_eval", "review"]:
                    ix = np.array([index[k] for k in cfg["roles"][role]])
                    b = {k: train[k][ix] for k in ["v", "t", "labels"]}
                    z[role] = predict(method, task, seed, b)
                    truth[role] = y(b, task)
                fit = minimize_scalar(
                    lambda lt, z=z, truth=truth: confidence(z["cal_fit"], truth["cal_fit"], np.exp(lt))[
                        "nll"
                    ],
                    bounds=(-5, 5),
                    method="bounded",
                )
                temperature = float(np.exp(fit.x))
                policies = [
                    risk(z["review"], truth["review"], temperature, float(t)) for t in np.linspace(0, 1, 101)
                ]
                eligible = [
                    p for p in policies if p["coverage"] >= 0.5 and p["risk"] is not None and p["risk"] <= 0.1
                ]
                policy = max(eligible, key=lambda p: (p["coverage"], p["threshold"])) if eligible else None
                calibrations[f"{method}_{task}_{seed}"] = dict(
                    temperature=temperature,
                    policy=policy,
                    heldout=confidence(z["cal_eval"], truth["cal_eval"], temperature),
                    heldout_raw=confidence(z["cal_eval"], truth["cal_eval"], 1.0),
                    risk_coverage=policies,
                    warning="English only; contextual zero calibration is batch-distribution dependent",
                )
    write_json(out / "calibration.json", calibrations)
    # Everything affecting test predictions is persisted before test is opened.
    lock = dict(
        config=cfg,
        calibration_sha256=file_hash(out / "calibration.json"),
        heads={str(k): file_hash(out / f"head_{k[0]}_{k[1]}.npz") for k in models},
        frozen_zero_sha256=file_hash("frozen_zero.npz"),
    )
    write_json(out / "test_lock.json", lock)
    for split in ["dev", "test"]:
        block = encode(split)
        scores = {}
        for method in ["zero_shot", "few_shot"]:
            for task in ["2way", "6way"]:
                for seed in cfg["seeds"]:
                    start = time.perf_counter()
                    z = predict(method, task, seed, block)
                    elapsed = time.perf_counter() - start
                    target = y(block, task)
                    fn = binary_metrics if task == "2way" else metrics
                    key = f"{method}_{task}_{seed}"
                    scores[key] = z
                    c = calibrations[key]
                    records.append(
                        dict(
                            split=split,
                            method=method,
                            task=task,
                            seed=seed,
                            metrics=fn(target, z.argmax(1)),
                            confidence=confidence(z, target, c["temperature"]),
                            review=risk(z, target, c["temperature"], c["policy"]["threshold"])
                            if c["policy"]
                            else dict(review_all=True),
                            inference_seconds=elapsed,
                        )
                    )
                    print("[EVALUATED]", split, key, records[-1]["metrics"]["macro_f1"], flush=True)
        np.savez_compressed(out / f"{split}_logits.npz", **scores)
        write_json(out / f"{split}_truth.json", dict(ids=block["ids"], labels=block["labels"].tolist()))
        write_json(out / "runs.json", records)
    summaries = []
    for split in ["dev", "test"]:
        for method in ["zero_shot", "few_shot"]:
            for task in ["2way", "6way"]:
                rr = [r for r in records if (r["split"], r["method"], r["task"]) == (split, method, task)]
                summaries.append(
                    dict(
                        split=split,
                        method=method,
                        task=task,
                        macro_f1_mean=float(np.mean([r["metrics"]["macro_f1"] for r in rr])),
                        macro_f1_std=float(np.std([r["metrics"]["macro_f1"] for r in rr], ddof=1)),
                    )
                )
    write_json(
        out / "summary.json",
        dict(
            results=summaries,
            zero_seed_meaning="batch grouping",
            few_seed_meaning="support sampling",
            evidence_status="not_computed",
            evidence_reason_codes=["FINAL_BULK_EXPLANATION_NOT_RUN"],
            artifact_bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        ),
    )
    seal_files(out)


if __name__ == "__main__":
    import sys

    with threadpool_limits(limits=4):
        execute(sys.argv[1], sys.argv[2])
