"""Bounded real-image test of full-frame coverage versus center-crop information loss."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.binary import binary_labels, binary_metrics, group_anchors, predict_binary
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
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import metrics
from fakeddit_v3.models import load_head
from fakeddit_v3.views import full_frame
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes, predict


def execute(config_path, output):
    config = read_json(config_path)
    ref = read_json(config["reference_config"])
    study = Path(ref["study"])
    if config["test_enabled"] is not False or (
        config["samples_per_source_class"],
        config["maximum_image_encodings"],
    ) not in {(10, 66), (20, 126), (None, 1503)}:
        raise ValueError("Explicit bounded dev view study required")
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    chosen = []
    excluded = set()
    if config.get("exclude_source"):
        exclusion = Path(config["exclude_source"])
        verify_files(exclusion)
        excluded = set(read_json(exclusion / "plan.json")["ids"])
    for label in range(6):
        candidates = [i for i, y in enumerate(dev["labels"]) if y == label and dev["ids"][i] not in excluded]
        chosen.extend(
            sorted(candidates, key=lambda i: digest([config["selection_salt"], dev["ids"][i]]))[
                : config["samples_per_source_class"]
            ]
        )
    full_cohort = config.get("selection_mode") == "all_dev_model"
    if full_cohort:
        if config["samples_per_source_class"] is not None or len(dev["ids"]) != 1497 or excluded:
            raise ValueError("Full view study requires exactly1497 dev_model IDs and no exclusions")
        chosen = list(range(len(dev["ids"])))
    elif config["samples_per_source_class"] is None or len(chosen) != 6 * config["samples_per_source_class"]:
        raise ValueError("Pilot quota unavailable; refusing silent reduction")
    rows, _, _ = read_split(ref["dataset"], "dev")
    lookup = {r["id"]: r for r in rows}
    samples = [lookup[dev["ids"][i]] for i in chosen]
    lock = read_json(config["runtime"])
    cached = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for k in [
        "checkpoint_sha256",
        "tokenizer_files",
        "model_config_sha256",
        "preprocessing",
        "context_length",
    ]:
        if cached[k] != lock[k]:
            raise ValueError("Encoder/cache assets changed")
    six, two = Path(config["six_source"]), Path(config["two_source"])
    for p in [six, two]:
        verify_files(p)
    for p in [read_json(six / "query_ids.json")["dev_model"], read_json(two / "identity.json")["query_ids"]]:
        if p != dev["ids"]:
            raise ValueError("Query IDs changed")
    reused = {}
    for reuse_path in config.get("reuse_sources", []):
        reuse = Path(reuse_path)
        verify_files(reuse)
        prior = read_json(reuse / "plan.json")
        if (
            prior["cohort"] != dev["cohort"]
            or prior["dev_fingerprint"] != dev["fingerprint"]
            or prior["config"]["view_size"] != config["view_size"]
            or prior["config"]["fill"] != config["fill"]
        ):
            raise ValueError("Full-frame reuse identity mismatch")
        prior_encoder = read_json(reuse / "encoder.json")
        for key in [
            "checkpoint_sha256",
            "tokenizer_files",
            "model_config_sha256",
            "preprocessing",
            "context_length",
        ]:
            if prior_encoder[key] != lock[key]:
                raise ValueError("Reused view encoder asset mismatch")
        with np.load(reuse / "features.npz", allow_pickle=False) as features:
            for i, key in enumerate(prior["ids"]):
                if key in reused:
                    raise ValueError("Duplicate reused view ID")
                reused[key] = features["full_frame"][i].copy()
    with exclusive_output(output) as out:
        started = time.perf_counter()
        torch.set_num_threads(4)
        print(
            f"Load pinned frozen CPU encoder; budget{config['maximum_image_encodings']} images; no text encoding; test closed",
            flush=True,
        )
        encoder = MetaCLIPEncoder(lock, device="cpu")
        views, boxes, parity, missing = [], [], [], []
        labels = dev["labels"][chosen]
        parity_positions = [int(np.flatnonzero(labels == c)[0]) for c in range(6)]
        for i, row in enumerate(samples):
            if file_hash(row["image"]) != row["image_sha256"]:
                raise ValueError("Image hash mismatch")
            with Image.open(row["image"]) as source:
                source.load()
                view, meta = full_frame(source, config["view_size"], tuple(config["fill"]))
                if i in parity_positions:
                    parity.append(source.copy())
            if row["id"] not in reused:
                views.append(view)
                missing.append(i)
            boxes.append(dict(id=row["id"], **meta))
        encoded = []
        for offset in range(0, len(views), config["batch_size"]):
            encoded.append(encoder.encode_images(views[offset : offset + config["batch_size"]]))
            if offset % 20 == 0 or offset + config["batch_size"] >= len(views):
                print(
                    "Full-frame encoded",
                    min(offset + config["batch_size"], len(views)),
                    "/",
                    len(views),
                    flush=True,
                )
        vf = np.empty_like(dev["v"][chosen])
        if encoded:
            vf[missing] = np.concatenate(encoded)
        for i, row in enumerate(samples):
            if row["id"] in reused:
                vf[i] = reused[row["id"]]
        vc = dev["v"][chosen]
        t = dev["t"][chosen]
        vp = np.concatenate([encoder.encode_images(parity[i : i + 2]) for i in range(0, 6, 2)])
        np.testing.assert_allclose(vp, vc[parity_positions], atol=1e-4)
        elapsed = time.perf_counter() - started
        write_json(out / "encoder.json", encoder.metadata)
        del encoder
        p = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
        scores = {}
        runs = []
        for task in ["2way", "6way"]:
            metric = binary_metrics if task == "2way" else metrics
            truth = binary_labels(dev["labels"][chosen]) if task == "2way" else dev["labels"][chosen]
            if task == "6way":
                zc, zf = [predict(v, t, p, "weighted_vt")["scores"] for v in [vc, vf]]
                for method, z in [("center", zc), ("full_frame", zf), ("two_view_mean", (zc + zf) / 2)]:
                    key = "zero_6way_" + method
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            task=task,
                            mode="zero_shot",
                            method=method,
                            metrics=metric(truth, z.argmax(1)),
                        )
                    )
            else:
                image_anchor, title_anchor = [
                    group_anchors(unit(p[name].mean(1))) for name in ["image", "title"]
                ]
                zc, zf = [0.75 * (v @ image_anchor.T) + 0.25 * (t @ title_anchor.T) for v in [vc, vf]]
                for method, z in [("center", zc), ("full_frame", zf), ("two_view_mean", (zc + zf) / 2)]:
                    key = "zero_2way_" + method
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            task=task,
                            mode="zero_shot",
                            method=method,
                            metrics=metric(truth, z.argmax(1)),
                        )
                    )
            oldtwo = read_json(two / "comparison.json")["task2"]["selected"]
            source_runs = read_json(two / "runs.json")
            for seed in ref["seeds"]:
                if task == "6way":
                    model = load_head(six / f"seed_{seed}" / "head")
                    zc, zf = [model.predict(v, t)["logits"] for v in [vc, vf]]
                else:
                    key = next(
                        r["key"] for r in source_runs if r["key"] in oldtwo["keys"] and r["seed"] == seed
                    )
                    with np.load(two / "heads" / (key + ".npz"), allow_pickle=False) as m:
                        zc, zf = [predict_binary(m, v, t)["logits"] for v in [vc, vf]]
                for method, z in [("center", zc), ("full_frame", zf), ("two_view_mean", (zc + zf) / 2)]:
                    key = f"few_{task}_{method}_{seed}"
                    scores[key] = z
                    runs.append(
                        dict(
                            key=key,
                            task=task,
                            mode="few_shot",
                            seed=seed,
                            method=method,
                            metrics=metric(truth, z.argmax(1)),
                            corrected=int(np.sum((zc.argmax(1) != truth) & (z.argmax(1) == truth))),
                            broken=int(np.sum((zc.argmax(1) == truth) & (z.argmax(1) != truth))),
                        )
                    )
        write_json(
            out / "plan.json",
            dict(
                config=config,
                ids=[r["id"] for r in samples],
                cohort=dev["cohort"],
                dev_fingerprint=dev["fingerprint"],
                test_opened=False,
                image_encodings=len(missing) + len(parity),
                reused_image_features=len(samples) - len(missing),
                text_encodings=0,
                wall_seconds_including_encoder_init=elapsed,
                cache_parity_max_error=float(np.abs(vp - vc[parity_positions]).max()),
                confidence_validated_for_new_preprocessing=False,
                semantic_evidence_validated=False,
                full_cohort_result=full_cohort,
                excluded_ids=sorted(excluded),
                code_sha256=file_hash(Path(__file__)),
            ),
        )
        write_json(out / "views.json", boxes)
        write_json(out / "runs.json", runs)
        write_json(
            out / "truth.json",
            dict(
                ids=[r["id"] for r in samples],
                labels_6way=dev["labels"][chosen].tolist(),
                labels_2way=binary_labels(dev["labels"][chosen]).tolist(),
            ),
        )
        np.savez_compressed(out / "features.npz", center=vc, full_frame=vf, title=t)
        np.savez_compressed(out / "scores.npz", **scores)
        seal_files(out)
        print(
            f"View study complete; new images{len(missing) + len(parity)}; full_dev_model={full_cohort}; test closed",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/fakeddit_v3/full_frame_pilot_v1.json")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    execute(args.config, args.output)
