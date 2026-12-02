"""Train-only alignment/score debiasing and paired two/six-way cross-encoder controls."""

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
from fakeddit_v3.cross_encoder import align_images, fit_alignment, fit_score_stats, score_transform
from fakeddit_v3.dataset import read_split
from fakeddit_v3.encoding import load_cache, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.head_trials import fit_affine, predict_affine
from fakeddit_v3.openai_clip import OpenAICLIPEncoder, checked_tokens
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def context(config_path):
    cfg = read_json(config_path)
    native = read_json(cfg["reference_config"])
    ref = read_json(native["reference_config"])
    if cfg["test_enabled"] is not False or cfg["seeds"] != ref["seeds"]:
        raise ValueError("Locked dev-only protocol required")
    encoded = Path(cfg["encoded"])
    verify_files(encoded)
    runtime = read_json(encoded / "runtime.json")
    cache = load_cache(encoded / "cache", runtime["cache_fingerprint"])
    return cfg, native, ref, cache


def complete_train(config_path, output, device):
    import torch
    from PIL import Image

    cfg, native, ref, cache = context(config_path)
    rows, _, manifest = read_split(ref["dataset"], "train")
    old = {key: i for i, key in enumerate(cache["ids"])}
    missing = [r for r in rows if r["id"] not in old]
    if len(rows) != cfg["expected_train"] or len(missing) != cfg["expected_missing"]:
        raise ValueError("Training pool/reuse quota changed")
    torch.set_num_threads(cfg["threads"])
    with exclusive_output(output) as out:
        start = time.perf_counter()
        encoder = OpenAICLIPEncoder(native["checkpoint"], device=device)
        if digest(encoder.metadata) != digest(cache["metadata"]["encoder"]):
            raise ValueError("Reused OpenAI encoder fingerprint changed")
        checked_tokens(encoder.tokenizer, [r["text"] for r in rows])
        extra = {}
        for offset in range(0, len(missing), cfg["batch_size"]):
            chunk = missing[offset : offset + cfg["batch_size"]]
            images = []
            try:
                for row in chunk:
                    if file_hash(row["image"]) != row["image_sha256"]:
                        raise ValueError("Training image hash mismatch")
                    with Image.open(row["image"]) as image:
                        images.append(image.copy())
                v = encoder.encode_images(images)
                t = encoder.encode_texts([r["text"] for r in chunk])
                for i, row in enumerate(chunk):
                    extra[row["id"]] = (v[i], t[i])
            finally:
                for image in images:
                    image.close()
        pairs = [
            (cache["v"][old[r["id"]]], cache["t"][old[r["id"]]]) if r["id"] in old else extra[r["id"]]
            for r in rows
        ]
        ordered = [dict(id=r["id"], text=r["text"], image_sha256=r["image_sha256"]) for r in rows]
        identity = dict(cohort=cache["metadata"]["cohort"], ordered_inputs=ordered, encoder=encoder.metadata)
        np.savez_compressed(
            out / "features.npz", v=np.stack([p[0] for p in pairs]), t=np.stack([p[1] for p in pairs])
        )
        write_json(
            out / "metadata.json",
            dict(ids=[r["id"] for r in rows], fingerprint=digest(identity), identity=identity),
        )
        write_json(
            out / "completion.json",
            dict(
                test_opened=False,
                rows=len(rows),
                reused=len(rows) - len(missing),
                new_image_encodings=len(missing),
                new_title_encodings=len(missing),
                wall_seconds=time.perf_counter() - start,
                cohort_fingerprint=manifest["cohort_fingerprint"],
                source=str(cfg["encoded"]),
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        seal_files(out)
    print("Completed full2999-train OpenAI feature pool; no labels passed to encoder", flush=True)


def experiment(config_path, full_train, output):
    cfg, native, ref, cache = context(config_path)
    full_train = Path(full_train)
    verify_files(full_train)
    open_train = load_cache(full_train, read_json(full_train / "metadata.json")["fingerprint"])
    study = Path(ref["study"])
    train = feature_block(ref["dataset"], study / "train_cache", "train")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    prepared = Path(cfg["prepared"])
    verify_files(prepared)
    plan = read_json(prepared / "plan.json")
    if (
        open_train["ids"] != train["ids"]
        or cache["ids"][: len(dev["ids"])] != dev["ids"]
        or dev["ids"] != plan["dev_ids"]
        or train["cohort"] != plan["cohort"]
        or set(train["group_ids"]) & set(dev["group_ids"])
    ):
        raise ValueError("Cross-encoder train/query identity mismatch")
    expected_train = read_json(study / "train_cache/metadata.json")["identity"]["ordered_inputs"]
    expected_dev = {
        r["id"]: r for r in read_json(study / "dev_cache/metadata.json")["identity"]["ordered_inputs"]
    }
    if open_train["metadata"]["ordered_inputs"] != expected_train or cache["metadata"]["ordered_inputs"][
        : len(dev["ids"])
    ] != [expected_dev[key] for key in dev["ids"]]:
        raise ValueError("Cross-encoder original title/image hashes differ")
    n = len(dev["ids"])
    feature = {
        "meta": dict(train_v=train["v"], train_t=train["t"], v=dev["v"], t=dev["t"]),
        "openai": dict(train_v=open_train["v"], train_t=open_train["t"], v=cache["v"][:n], t=cache["t"][:n]),
    }
    prototypes = {
        "meta": load_prototypes(study / "prototypes", read_json(study / "bank.json")),
        "openai": load_prototypes(
            Path(cfg["encoded"]) / "prototypes", read_json(Path(cfg["encoded"]) / "bank.json")
        ),
    }
    scores, runs, diagnostic = {}, [], {}
    index = {key: i for i, key in enumerate(train["ids"])}
    with exclusive_output(output) as out:
        (out / "maps").mkdir()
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
                train_ids=train["ids"],
                dev_ids=dev["ids"],
                cohort=dev["cohort"],
                support=plan["support"],
                full_train_cache=str(full_train),
                train_fingerprint=train["fingerprint"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                new_encodings=0,
                source={
                    str(p): file_hash(p)
                    for p in [Path(__file__), Path(config_path), Path("src/fakeddit_v3/cross_encoder.py")]
                },
            ),
        )
        for image_name, title_name in [
            ("meta", "meta"),
            ("openai", "openai"),
            ("meta", "openai"),
            ("openai", "meta"),
        ]:
            image, title = feature[image_name], feature[title_name]
            route = image_name + "_image_" + title_name + "_title"
            maps = {}
            if image_name != title_name:
                for mode in cfg["alignment_modes"]:
                    mapping = fit_alignment(
                        image["train_v"],
                        title["train_v"],
                        random_control=mode == "random_control",
                        seed=cfg["seed"],
                    )
                    maps[mode] = dict(
                        train_v=align_images(mapping, image["train_v"]), v=align_images(mapping, image["v"])
                    )
                    np.savez_compressed(out / "maps" / (route + "_" + mode + ".npz"), **mapping)
                    diagnostic[route + "_" + mode] = dict(
                        dev_image_cosine=float(np.sum(maps[mode]["v"] * title["v"], 1).mean()),
                        fit_images=len(train["ids"]),
                        labels_used=False,
                        dev_used_for_fit=False,
                    )
            for task in ["2way", "6way"]:
                metric = metrics if task == "6way" else binary_metrics
                y = dev["labels"] if task == "6way" else (dev["labels"] > 0).astype(int)
                sy = train["labels"] if task == "6way" else (train["labels"] > 0).astype(int)
                anchors = {k: [unit(prototypes[k][m].mean(1)) for m in ["image", "title"]] for k in feature}
                if task == "2way":
                    anchors = {k: list(map(group_anchors, values)) for k, values in anchors.items()}
                ai, at = anchors[image_name][0], anchors[title_name][1]
                combinations = {
                    "late": (
                        0.75 * (image["train_v"] @ ai.T) + 0.25 * (title["train_t"] @ at.T),
                        0.75 * (image["v"] @ ai.T) + 0.25 * (title["t"] @ at.T),
                    )
                }
                for mode, values in maps.items():
                    target_ai = anchors[title_name][0]
                    combinations[mode] = (
                        0.75 * (values["train_v"] @ target_ai.T) + 0.25 * (title["train_t"] @ at.T),
                        0.75 * (values["v"] @ target_ai.T) + 0.25 * (title["t"] @ at.T),
                    )
                for pairing, (train_z, z) in combinations.items():
                    stats = fit_score_stats(train_z)
                    np.savez_compressed(out / "maps" / f"{route}_{task}_{pairing}_score_stats.npz", **stats)
                    for mode in cfg["zero_modes"]:
                        key = f"zero_{task}_{route}_{pairing}_{mode}"
                        values = score_transform(z, stats, mode)
                        scores[key] = values
                        runs.append(
                            dict(
                                key=key,
                                regime="zero_shot"
                                if pairing == "late" and mode == "raw"
                                else "unlabeled_adaptation",
                                task=task,
                                route=route,
                                pairing=pairing,
                                mode=mode,
                                metrics=metric(y, values.argmax(1)),
                            )
                        )
                for pairing, values in maps.items():
                    raw = probe_features(values["v"], title["t"], "vtr_raw")
                    for method in cfg["few_methods"]:
                        for seed in cfg["seeds"]:
                            support = plan["support"][task][str(seed)]
                            ix = [index[k] for k in support]
                            v, t = values["train_v"][ix], title["train_t"][ix]
                            start = time.perf_counter()
                            if task == "2way":
                                model = fit_binary(
                                    v, t, sy[ix], method, cfg["C"][task], anchors[title_name][0], at
                                )
                            elif method == "semantic_covariance":
                                model = fit_semantic_covariance(
                                    v, t, sy[ix], cfg["C"][task], anchors[title_name][0], at
                                )
                            else:
                                x = probe_features(v, t, "vtr_raw")
                                if method == "vt_raw":
                                    x = x[:, : 2 * v.shape[1]]
                                model = fit_affine(x, sy[ix], cfg["C"][task])
                            elapsed = time.perf_counter() - start
                            key = f"few_{task}_{route}_{pairing}_{method}_{seed}"
                            start = time.perf_counter()
                            query = raw[:, : 2 * v.shape[1]] if method == "vt_raw" else raw
                            z = predict_affine(model, query)
                            inference = time.perf_counter() - start
                            scores[key] = z
                            target = out / "heads" / (key + ".npz")
                            np.savez_compressed(target, **model)
                            with np.load(target, allow_pickle=False) as saved:
                                np.testing.assert_array_equal(predict_affine(saved, query), z)
                            runs.append(
                                dict(
                                    key=key,
                                    regime="few_shot",
                                    task=task,
                                    route=route,
                                    pairing=pairing,
                                    method=method,
                                    C=cfg["C"][task],
                                    seed=seed,
                                    support_ids=support,
                                    metrics=metric(y, z.argmax(1)),
                                    fit_seconds=elapsed,
                                    inference_seconds=inference,
                                    artifact_bytes=target.stat().st_size,
                                    parameter_count=int(model["weight"].size + model["bias"].size),
                                )
                            )
                print(route, task, "done", flush=True)
        np.savez_compressed(out / "scores.npz", **scores)
        write_json(out / "runs.json", runs)
        write_json(out / "alignment_diagnostics.json", diagnostic)
        seal_files(out)
    print("Cross-encoder experiment completed", len(runs), "metric records; test closed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["complete_train", "experiment"], required=True)
    p.add_argument("--config", default="configs/fakeddit_v3/cross_encoder_trial_v1.json")
    p.add_argument("--full-train")
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    a = p.parse_args()
    with threadpool_limits(limits=4):
        if a.stage == "complete_train":
            complete_train(a.config, a.output, a.device)
        else:
            experiment(a.config, a.full_train, a.output)
