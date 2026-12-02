"""Dev-only comparison of canonical global/local frozen MetaCLIP2 feature maps."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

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
from fakeddit_v3.encoding import unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.token_features import load_token_cache
from fakeddit_v3.token_heads import (
    fit_token_head,
    local_summary,
    local_zero_scores,
    token_contributions,
    token_design,
)
from fakeddit_v3.workflow import feature_block


def execute(config_path, output):
    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"]:
        raise ValueError("Locked dev-only task/seed protocol required")
    prepared, legacy = Path(cfg["prepared"]), Path(cfg["legacy_baseline"])
    verify_files(prepared)
    verify_files(legacy)
    oldplan = read_json(prepared / "plan.json")
    packet = read_json(prepared / "inputs.json")
    cache = load_token_cache(cfg["cache"])
    meta = cache["metadata"]
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    if (
        meta["cohort"] != dev["cohort"]
        or train["cohort"] != dev["cohort"]
        or cache["ids"] != [r["id"] for r in packet]
        or meta["ordered_inputs"] != [{k: r[k] for k in ["id", "text", "image_sha256"]} for r in packet]
        or oldplan["dev_ids"] != dev["ids"]
        or cache["ids"][: len(dev["ids"])] != dev["ids"]
        or read_json(legacy / "truth.json")["ids"] != dev["ids"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Cohort/ordered inputs/support/query identity mismatch")
    bank = read_json(Path(cfg["cache"]) / "prompt_bank.json")
    if digest(bank) != digest(read_json(study / "bank.json")):
        raise ValueError("Native prompt bank changed")
    dim = cache["v"].shape[1]
    p = np.load(Path(cfg["cache"]) / "prompt_global.npy", allow_pickle=False).reshape(6, 3, 2, dim)
    anchors = [unit(p[:, :, i].mean(1)) for i in range(2)]
    pm = np.load(Path(cfg["cache"]) / "prompt_mask.npy", allow_pickle=False)
    pt = np.load(Path(cfg["cache"]) / "prompt_tokens.npy", allow_pickle=False).astype(float)
    pt /= np.maximum(np.linalg.norm(pt, axis=-1, keepdims=True), 1e-12)
    pl = unit((pt * pm[:, :, None]).sum(1) / pm.sum(1, keepdims=True)).reshape(6, 3, 2, dim)
    local_anchors = [unit(pl[:, :, i].mean(1)) for i in range(2)]
    n = len(dev["ids"])
    ix = {k: j for j, k in enumerate(cache["ids"])}
    ty = {k: int(y) for k, y in zip(train["ids"], train["labels"], strict=True)}
    summary = local_summary(cache["image_tokens"], cache["text_tokens"], cache["text_mask"])
    scores, records, branch = {}, [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"],
                labels_6way=dev["labels"].tolist(),
                labels_2way=(dev["labels"] > 0).astype(int).tolist(),
            ),
        )
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                cohort=dev["cohort"],
                cache_fingerprint=cache["fingerprint"],
                dev_ids=dev["ids"],
                support=oldplan["support"],
                test_opened=False,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/token_heads.py")]
                },
            ),
        )
        with np.load(legacy / "scores.npz", allow_pickle=False) as old:
            for task in cfg["tasks"]:
                metric = metrics if task == "6way" else binary_metrics
                y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
                ai, at = anchors if task == "6way" else map(group_anchors, anchors)
                li, lt = local_anchors if task == "6way" else map(group_anchors, local_anchors)
                key = "legacy_zero_" + task
                scores[key] = old[f"zero_{task}_center"]
                records.append(
                    dict(
                        key=key,
                        task=task,
                        phase="zero",
                        method="legacy_global",
                        seed=None,
                        metrics=metric(y, scores[key].argmax(1)),
                    )
                )
                for method in cfg["zero_methods"]:
                    start = time.perf_counter()
                    z = local_zero_scores(
                        cache["v"][:n],
                        cache["t"][:n],
                        cache["image_tokens"][:n],
                        cache["text_tokens"][:n],
                        cache["text_mask"][:n],
                        ai,
                        at,
                        method=method,
                        local_image_anchors=li,
                        local_title_anchors=lt,
                    )
                    key = f"zero_{task}_{method}"
                    scores[key] = z
                    records.append(
                        dict(
                            key=key,
                            task=task,
                            phase="zero",
                            method=method,
                            seed=None,
                            inference_seconds=time.perf_counter() - start,
                            metrics=metric(y, z.argmax(1)),
                            evidence_status="not_computed",
                            calibration_status="not_fitted",
                        )
                    )
                for seed in cfg["seeds"]:
                    ids = oldplan["support"][task][str(seed)]
                    rows = [ix[k] for k in ids]
                    sy = np.array([ty[k] for k in ids])
                    if task == "2way":
                        sy = (sy > 0).astype(int)
                    if not np.array_equal(np.bincount(sy), np.full(6 if task == "6way" else 2, 64)):
                        raise ValueError("Locked64/class support quota changed")
                    key = f"legacy_few_{task}_{seed}"
                    scores[key] = old[f"few_{task}_center_{seed}"]
                    records.append(
                        dict(
                            key=key,
                            task=task,
                            phase="few",
                            method="legacy_global",
                            seed=seed,
                            metrics=metric(y, scores[key].argmax(1)),
                        )
                    )
                    for method in cfg["few_methods"]:
                        x = token_design(cache["v"], cache["t"], summary, method)
                        start = time.perf_counter()
                        model = fit_token_head(x[rows], sy, dim, cfg["C"][task], ai, at)
                        fit_seconds = time.perf_counter() - start
                        if method == "global":
                            reference = fit_semantic_covariance(
                                cache["v"][rows], cache["t"][rows], sy, cfg["C"][task], ai, at
                            )
                            np.testing.assert_allclose(
                                predict_affine(model, x[:n]), predict_affine(reference, x[:n]), atol=5e-5
                            )
                        start = time.perf_counter()
                        z = predict_affine(model, x[:n])
                        inference_seconds = time.perf_counter() - start
                        key = f"few_{task}_{method}_{seed}"
                        target = out / "heads" / (key + ".npz")
                        np.savez_compressed(target, **model)
                        with np.load(target, allow_pickle=False) as saved:
                            np.testing.assert_array_equal(predict_affine(saved, x[:n]), z)
                        scores[key] = z
                        branch[key] = token_contributions(model, x[:n], dim)
                        records.append(
                            dict(
                                key=key,
                                task=task,
                                phase="few",
                                method=method,
                                seed=seed,
                                support_ids=ids,
                                C=cfg["C"][task],
                                feature_width=x.shape[1],
                                parameter_count=model["weight"].size + model["bias"].size,
                                fit_seconds=fit_seconds,
                                inference_seconds=inference_seconds,
                                artifact_bytes=target.stat().st_size,
                                metrics=metric(y, z.argmax(1)),
                                evidence_status="not_computed",
                                calibration_status="not_fitted",
                            )
                        )
                        del x
                    print("Token head complete", task, seed, flush=True)
        summaries = []
        for task in cfg["tasks"]:
            for method in ["legacy_global", *cfg["few_methods"]]:
                runs = [
                    r for r in records if r["phase"] == "few" and r["task"] == task and r["method"] == method
                ]
                fields = {}
                for field in ["macro_f1", "accuracy", "balanced_accuracy", "recall"]:
                    values = np.array([r["metrics"][field] for r in runs])
                    fields[field + "_mean"] = values.mean(0).tolist()
                    fields[field + "_std"] = values.std(0, ddof=1).tolist()
                summaries.append(dict(task=task, method=method, seeds=cfg["seeds"], **fields))
        write_json(out / "summary.json", summaries)
        write_json(out / "runs.json", records)
        write_json(
            out / "cache_rebuild.json",
            dict(
                reference_drift=meta["reference_drift"],
                old_image_max_error=meta["global_image_error"],
                old_title_max_error=meta["global_title_error"],
                cache_fingerprint=cache["fingerprint"],
                note="Compare native vs legacy_global before attributing local-method gains.",
            ),
        )
        np.savez_compressed(out / "scores.npz", **scores)
        np.savez_compressed(out / "branch_contributions.npz", **branch)
        seal_files(out)
        print("Token comparison sealed", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/token_heads_v1.json")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    with threadpool_limits(limits=4):
        execute(args.config, args.output)
