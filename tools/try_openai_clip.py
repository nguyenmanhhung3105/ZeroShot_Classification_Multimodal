"""Prepare, encode and compare OpenAI CLIP on locked MetaCLIP train supports/dev queries."""

import argparse
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary import binary_metrics, fit_binary, group_anchors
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
from fakeddit_v3.dataset import read_split
from fakeddit_v3.encoding import build_cache, load_cache, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import fit_affine, predict_affine
from fakeddit_v3.openai_clip import ARCH, OpenAICLIPEncoder, checked_tokens
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import build_prototypes, load_prototypes


def prepare(config_path, output):
    import open_clip

    cfg = read_json(config_path)
    ref = read_json(cfg["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"]:
        raise ValueError("Locked dev-only configuration required")
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    six, two = Path(cfg["six_source"]), Path(cfg["two_source"])
    for source in [six, two]:
        verify_files(source)
    frozen = read_json(six / "frozen_candidate.json")
    identity = read_json(two / "identity.json")
    support = {"6way": frozen["support"], "2way": identity["task2_support"]}
    union = set(k for task in support.values() for keys in task.values() for k in keys)
    ids = [k for k in train["ids"] if k in union]
    if (
        len(ids) != cfg["expected_support_union"]
        or len(dev["ids"]) != cfg["expected_dev_count"]
        or identity["query_ids"] != dev["ids"]
        or read_json(six / "query_ids.json")["dev_model"] != dev["ids"]
        or frozen["cohort"] != dev["cohort"]
        or identity["cohort"] != dev["cohort"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Reference IDs/cohort/support changed")
    rows = {}
    for split in ["train", "dev"]:
        source_rows, _, _ = read_split(ref["dataset"], split)
        rows.update({r["id"]: r for r in source_rows})
    samples = [{k: rows[key][k] for k in ["id", "image", "text", "image_sha256"]} for key in dev["ids"] + ids]
    tokenizer = open_clip.get_tokenizer(ARCH)
    # Fail before any image encoding. Never silently remove/replace an overflow support.
    checked_tokens(tokenizer, [r["text"] for r in samples])
    bank = read_json(study / "bank.json")
    checked_tokens(tokenizer, [p[k] for c in bank["classes"] for p in c["pairs"] for k in ["image", "title"]])
    lookup = dict(zip(train["ids"], train["labels"].tolist(), strict=True))
    with exclusive_output(output) as out:
        write_json(out / "inputs.json", samples)
        write_json(
            out / "truth.json",
            dict(
                ids=dev["ids"] + ids,
                dev_labels=dev["labels"].tolist(),
                support_labels=[lookup[k] for k in ids],
            ),
        )
        write_json(
            out / "plan.json",
            dict(
                config=cfg,
                cohort=dev["cohort"],
                dev_ids=dev["ids"],
                train_ids=ids,
                support=support,
                bank_sha256=digest(bank),
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                context_overflows=0,
                images_to_encode=len(samples),
                no_model_loaded=True,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/openai_clip.py")]
                },
            ),
        )
        seal_files(out)
    print(
        "Prepared",
        len(dev["ids"]),
        "dev +",
        len(ids),
        "unique support images; zero text overflows; no weights loaded",
        flush=True,
    )


def encode(prepared, output, device):
    import torch
    from PIL import Image, ImageOps

    prepared = Path(prepared)
    verify_files(prepared)
    plan, samples = read_json(prepared / "plan.json"), read_json(prepared / "inputs.json")
    cfg = plan["config"]
    ref = read_json(cfg["reference_config"])
    torch.set_num_threads(cfg["threads"])
    with exclusive_output(output) as out:
        started = time.perf_counter()
        encoder = OpenAICLIPEncoder(cfg["checkpoint"], device=device)
        images = []
        try:
            for row in samples[:2]:
                with Image.open(row["image"]) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            v = encoder.encode_images(images)
            titles = [r["text"] for r in samples[:2]]
            t = encoder.encode_texts(titles)
            batch = torch.stack([encoder.preprocess(i) for i in images]).to(device)
            tokens = checked_tokens(encoder.tokenizer, titles).to(device)
            with torch.inference_mode():
                native, _ = encoder.model.get_logits(batch, tokens)
                expected = encoder.model.logit_scale.exp().item() * (v @ t.T)
            np.testing.assert_allclose(native.cpu().numpy(), expected, atol=1e-4)
            parity = float(np.abs(native.cpu().numpy() - expected).max())
        finally:
            for image in images:
                image.close()
        cache = build_cache(encoder, samples, plan["cohort"], out / "cache", cfg["batch_size"])
        bank = read_json(Path(ref["study"]) / "bank.json")
        if digest(bank) != plan["bank_sha256"]:
            raise ValueError("Prompt bank changed")
        build_prototypes(encoder, bank, out / "prototypes", text_batch_size=32)
        write_json(out / "bank.json", bank)
        write_json(
            out / "runtime.json",
            dict(
                encoder=encoder.metadata,
                cache_fingerprint=cache["fingerprint"],
                prepared=str(prepared),
                prepared_plan_sha256=file_hash(prepared / "plan.json"),
                native_forward_parity_max_error=parity,
                wall_seconds=time.perf_counter() - started,
                test_opened=False,
            ),
        )
        seal_files(out)
    print("OpenAI CLIP cache/prototypes complete; no test or classifier fitting", flush=True)


def fit_six(v, t, y, method, c, image, title):
    x = probe_features(v, t, "vtr_raw")
    if method != "semantic_covariance":
        return fit_affine(x[:, : 2 * v.shape[1]] if method == "vt_raw" else x, y, c)
    return fit_semantic_covariance(v, t, y, c, image, title)


def evaluate(prepared, encoded, output):
    prepared, encoded = Path(prepared), Path(encoded)
    for p in [prepared, encoded]:
        verify_files(p)
    plan, truth = read_json(prepared / "plan.json"), read_json(prepared / "truth.json")
    cfg = plan["config"]
    runtime = read_json(encoded / "runtime.json")
    if (
        runtime["prepared_plan_sha256"] != file_hash(prepared / "plan.json")
        or runtime["test_opened"] is not False
    ):
        raise ValueError("Prepared/encoded identity mismatch")
    ref = read_json(cfg["reference_config"])
    study = Path(ref["study"])
    cache = load_cache(encoded / "cache", runtime["cache_fingerprint"])
    if cache["ids"] != truth["ids"] or cache["ids"] != plan["dev_ids"] + plan["train_ids"]:
        raise ValueError("Cache order changed")
    meta = [
        feature_block(
            ref["dataset"],
            study / (split + "_cache"),
            split,
            **({"role": "dev_model"} if split == "dev" else {}),
        )
        for split in ["train", "dev"]
    ]
    if (
        meta[0]["fingerprint"] != plan["train_fingerprint"]
        or meta[1]["fingerprint"] != plan["dev_fingerprint"]
        or meta[1]["ids"] != plan["dev_ids"]
    ):
        raise ValueError("MetaCLIP reference cache/order changed")
    np.testing.assert_array_equal(meta[1]["labels"], truth["dev_labels"])
    ti = {k: i for i, k in enumerate(meta[0]["ids"])}
    ix = [ti[k] for k in plan["train_ids"]]
    n = len(plan["dev_ids"])
    sources = {
        "openai_clip_l14": (
            cache["v"][n:],
            cache["t"][n:],
            cache["v"][:n],
            cache["t"][:n],
            load_prototypes(encoded / "prototypes", read_json(encoded / "bank.json")),
        ),
        "metaclip2": (
            meta[0]["v"][ix],
            meta[0]["t"][ix],
            meta[1]["v"],
            meta[1]["t"],
            load_prototypes(study / "prototypes", read_json(study / "bank.json")),
        ),
    }
    records, scores = [], {}
    with exclusive_output(output) as out:
        (out / "heads").mkdir()
        write_json(out / "plan.json", plan)
        write_json(out / "truth.json", truth)
        for name, (tv, tt, v, t, proto) in sources.items():
            anchors = [unit(proto[k].mean(1)) for k in ["image", "title"]]
            raw = probe_features(v, t, "vtr_raw")
            for task in cfg["tasks"]:
                y = np.asarray(truth["dev_labels"])
                sy = np.asarray(truth["support_labels"])
                ai, at = anchors
                metric = metrics
                if task == "2way":
                    y, sy = (y > 0).astype(int), (sy > 0).astype(int)
                    ai, at = map(group_anchors, anchors)
                    metric = binary_metrics
                si, st = v @ ai.T, t @ at.T
                for method, z in [
                    ("image", si),
                    ("title", st),
                    ("vt_equal", 0.5 * (si + st)),
                    ("weighted_vt", 0.75 * si + 0.25 * st),
                ]:
                    key = f"{name}_zero_{task}_{method}"
                    scores[key] = z
                    records.append(
                        dict(
                            key=key,
                            backbone=name,
                            regime="zero_shot",
                            task=task,
                            method=method,
                            metrics=metric(y, z.argmax(1)),
                        )
                    )
                support_index = {k: i for i, k in enumerate(plan["train_ids"])}
                for method in cfg["methods"]:
                    for c in cfg["C"]:
                        for seed in cfg["seeds"]:
                            ids = plan["support"][task][str(seed)]
                            ix = [support_index[k] for k in ids]
                            start = time.perf_counter()
                            model = (
                                fit_binary(tv[ix], tt[ix], sy[ix], method, c, ai, at)
                                if task == "2way"
                                else fit_six(tv[ix], tt[ix], sy[ix], method, c, ai, at)
                            )
                            elapsed = time.perf_counter() - start
                            features = raw[:, : 2 * v.shape[1]] if method == "vt_raw" else raw
                            start = time.perf_counter()
                            z = predict_affine(model, features)
                            seconds = time.perf_counter() - start
                            key = f"{name}_few_{task}_{method}_C{c}_seed{seed}"
                            scores[key] = z
                            target = out / "heads" / (key + ".npz")
                            np.savez_compressed(target, **model)
                            with np.load(target, allow_pickle=False) as loaded:
                                np.testing.assert_array_equal(predict_affine(loaded, features), z)
                            records.append(
                                dict(
                                    key=key,
                                    backbone=name,
                                    regime="few_shot",
                                    task=task,
                                    method=method,
                                    C=c,
                                    seed=seed,
                                    support_ids=ids,
                                    metrics=metric(y, z.argmax(1)),
                                    fit_seconds=elapsed,
                                    inference_seconds=seconds,
                                    parameter_count=int(model["weight"].size + model["bias"].size),
                                    artifact_bytes=target.stat().st_size,
                                )
                            )
                        print(name, task, method, "C", c, "completed5 seeds", flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", records)
        grouped = {}
        for record in records:
            identity = (
                record["backbone"],
                record["regime"],
                record["task"],
                record["method"],
                record.get("C"),
            )
            grouped.setdefault(identity, []).append(record)
        summary = []
        for identity, rows in grouped.items():
            values = [r["metrics"]["macro_f1"] for r in rows]
            summary.append(
                dict(
                    backbone=identity[0],
                    regime=identity[1],
                    task=identity[2],
                    method=identity[3],
                    C=identity[4],
                    seed_count=len(rows),
                    macro_f1_mean=float(np.mean(values)),
                    macro_f1_std=float(np.std(values, ddof=1)) if len(rows) > 1 else None,
                    accuracy_mean=float(np.mean([r["metrics"]["accuracy"] for r in rows])),
                    recall_mean=np.mean([r["metrics"]["recall"] for r in rows], 0).tolist(),
                    source_keys=[r["key"] for r in rows],
                )
            )
        write_json(out / "comparison.json", summary)
        write_json(
            out / "provenance.json",
            dict(
                prepared=str(prepared),
                encoded=str(encoded),
                runtime=runtime,
                test_opened=False,
                calibration_validated=False,
                semantic_explanations_validated=False,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    print("Paired backbone comparison complete", len(records), "metric records", flush=True)


def review(source, output):
    source = Path(source)
    verify_files(source)
    plan, truth = read_json(source / "plan.json"), read_json(source / "truth.json")
    cfg = plan["config"]
    reference = read_json(cfg["reference_config"])
    rows = read_json(source / "runs.json")
    grouped = read_json(source / "comparison.json")
    baseline = Path(cfg["baseline_scores"])
    verify_files(baseline)
    if read_json(baseline / "truth.json")["ids"] != plan["dev_ids"] or plan["test_opened"] is not False:
        raise ValueError("Baseline query/test identity changed")
    matched = 0
    with (
        np.load(source / "scores.npz", allow_pickle=False) as saved,
        np.load(baseline / "scores.npz", allow_pickle=False) as old,
    ):
        for row in rows:
            task, key = row["task"], row["key"]
            y = np.asarray(truth["dev_labels"])
            if task == "2way":
                y = (y > 0).astype(int)
            computed = (binary_metrics if task == "2way" else metrics)(y, saved[key].argmax(1))
            for field in ["macro_f1", "accuracy", "balanced_accuracy", "recall", "confusion"]:
                np.testing.assert_allclose(computed[field], row["metrics"][field], atol=1e-12)
            if row["regime"] == "few_shot" and row["support_ids"] != plan["support"][task][str(row["seed"])]:
                raise ValueError("Support differs between classifiers")
            if row["backbone"] == "metaclip2":
                old_key = None
                if row["regime"] == "zero_shot" and row["method"] == "weighted_vt":
                    old_key = f"zero_{task}_center"
                if (
                    row["regime"] == "few_shot"
                    and row["method"] == "semantic_covariance"
                    and row["C"] == (1 if task == "2way" else 100)
                ):
                    old_key = f"few_{task}_center_{row['seed']}"
                if old_key:
                    np.testing.assert_allclose(saved[key], old[old_key], atol=5e-4)
                    np.testing.assert_array_equal(saved[key].argmax(1), old[old_key].argmax(1))
                    matched += 1
    comparisons = []
    for task in cfg["tasks"]:
        for regime in ["zero_shot", "few_shot"]:

            def primary(name, task=task, regime=regime):
                return next(
                    r
                    for r in grouped
                    if r["backbone"] == name
                    and r["task"] == task
                    and r["regime"] == regime
                    and r["method"] == ("weighted_vt" if regime == "zero_shot" else "semantic_covariance")
                    and (regime == "zero_shot" or r["C"] == (1 if task == "2way" else 100))
                )

            a, b = primary("metaclip2"), primary("openai_clip_l14")
            recall_delta = np.asarray(b["recall_mean"]) - a["recall_mean"]
            record = dict(
                task=task,
                regime=regime,
                metaclip=a,
                openai=b,
                macro_f1_delta=b["macro_f1_mean"] - a["macro_f1_mean"],
                recall_delta=recall_delta.tolist(),
            )
            if regime == "few_shot":
                delta = []
                for seed in cfg["seeds"]:
                    paired = [
                        next(
                            r
                            for r in rows
                            if r["key"] == f"{name}_few_{task}_semantic_covariance_C{a['C']}_seed{seed}"
                        )
                        for name in ["metaclip2", "openai_clip_l14"]
                    ]
                    delta.append(paired[1]["metrics"]["macro_f1"] - paired[0]["metrics"]["macro_f1"])
                policy = reference["promotion"]
                record.update(
                    seed_deltas=delta,
                    seed_wins=sum(d > 0 for d in delta),
                    passes_dev_screen=bool(
                        np.mean(delta) >= policy["minimum_mean_gain"]
                        and sum(d > 0 for d in delta) >= policy["required_seed_wins"]
                        and np.min(recall_delta) >= -policy["maximum_recall_drop"]
                    ),
                )
            comparisons.append(record)
    with exclusive_output(output) as out:
        write_json(
            out / "review.json",
            dict(
                source=str(source),
                metric_records_replayed=len(rows),
                frozen_metaclip_prediction_batches_matched=matched,
                primary_comparisons=comparisons,
                test_opened=False,
                full_dev_cohort=True,
                calibration_validated=False,
                explanation_validated=False,
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    print(
        [
            (r["task"], r["regime"], r["macro_f1_delta"], r.get("seed_wins"), r.get("passes_dev_screen"))
            for r in comparisons
        ]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["prepare", "encode", "evaluate", "review"], required=True)
    p.add_argument("--config", default="configs/fakeddit_v3/openai_clip_trial_v1.json")
    p.add_argument("--prepared")
    p.add_argument("--encoded")
    p.add_argument("--comparison")
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    a = p.parse_args()
    with threadpool_limits(limits=4):
        if a.stage == "prepare":
            prepare(a.config, a.output)
        elif a.stage == "encode":
            encode(a.prepared, a.output, a.device)
        elif a.stage == "evaluate":
            evaluate(a.prepared, a.encoded, a.output)
        else:
            review(a.comparison, a.output)
