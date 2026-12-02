"""Six-sample joint image/title branch pilot. Not a classification benchmark."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fakeddit_v3.common import (
    LABELS,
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
from fakeddit_v3.relations import contextual_prompts, cross_difference, derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import load_prototypes


def execute(study, dataset, output, config_path):
    study = Path(study)
    verify_files(study)
    config = read_json(config_path)
    if config["test_enabled"] is not False or len(config["sample_ids"]) != 6:
        raise ValueError("Six-sample dev pilot with test closed required")
    dev = feature_block(dataset, study / "dev_cache", "dev", role="dev_model")
    index = {k: i for i, k in enumerate(dev["ids"])}
    if not set(config["sample_ids"]) <= set(index):
        raise ValueError("Pilot IDs outside frozen dev_model")
    rows, _, _ = read_split(dataset, "dev")
    by_id = {r["id"]: r for r in rows}
    selected = [by_id[k] for k in config["sample_ids"]]
    for row in selected:
        if file_hash(row["image"]) != row["image_sha256"]:
            raise ValueError("Pilot image hash mismatch")
    ix = [index[r["id"]] for r in selected]
    v, t = dev["v"][ix], dev["t"][ix]
    texts = contextual_prompts([r["text"] for r in selected], config["templates"])
    blanks = [template.format(title="") for template in config["templates"]]
    if len(texts) + len(blanks) > config["maximum_text_encodings"]:
        raise ValueError("Text encoding budget exceeded")
    proto = load_prototypes(study / "prototypes", read_json(study / "bank.json"))
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    query_encoder = read_json(study / "dev_cache/metadata.json")["identity"]["encoder"]
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if (
            lock[key] != query_encoder[key]
            or proto["metadata"]["identity"]["encoder"][key] != query_encoder[key]
        ):
            raise ValueError("Checkpoint/tokenizer/preprocessing identity mismatch")
    torch.set_num_threads(4)
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                config=config,
                cohort=dev["cohort"],
                query_cache=dev["fingerprint"],
                checkpoint_sha256=lock["checkpoint_sha256"],
                source={p.name: file_hash(p) for p in [Path(__file__), Path("src/fakeddit_v3/relations.py")]},
                test_opened=False,
                labels_used=False,
                classification_accuracy=None,
                warning="Prior-exposed six-sample engineering pilot, not independent scientific evaluation",
            ),
        )
        write_json(
            stage / "inputs.json",
            [dict(id=r["id"], text=r["text"], image_sha256=r["image_sha256"]) for r in selected],
        )
        write_json(stage / "prompts.json", dict(contextual=texts, blank_controls=blanks))
        print("Encode at most42 title-conditioned/control prompts; no image encoding", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        all_texts = texts + blanks
        encoded = np.concatenate(
            [encoder.encode_texts(all_texts[i : i + 6]) for i in range(0, len(all_texts), 6)]
        )
        write_json(stage / "encoder.json", encoder.metadata)
        del encoder
        conditioned, blank = encoded[:36].reshape(6, 6, -1), encoded[36:]
        # Each [image i,title j,class c] entry is computed independently.
        relation = np.einsum("id,jcd->ijc", v, conditioned) - (v @ blank.T)[:, None, :]
        image = v @ unit(proto["image"].mean(1)).T
        title = t @ unit(proto["title"].mean(1)).T
        base = (
            config["base_image_weight"] * image[:, None, :]
            + (1 - config["base_image_weight"]) * title[None, :, :]
        )
        combined = (1 - config["relation_weight"]) * base + config["relation_weight"] * relation
        rows = []
        deltas = {}
        for seed in config["seeds"]:
            perm = derangement(config["sample_ids"], seed)
            n = np.arange(6)
            db = cross_difference(base[n, n], base[n, perm], base[perm, n], base[perm, perm])
            dr = cross_difference(relation[n, n], relation[n, perm], relation[perm, n], relation[perm, perm])
            dz = cross_difference(combined[n, n], combined[n, perm], combined[perm, n], combined[perm, perm])
            np.testing.assert_allclose(db, 0, atol=1e-6)
            np.testing.assert_allclose(dz, config["relation_weight"] * dr, atol=1e-6)
            deltas[f"seed{seed}_permutation"] = perm
            deltas[f"seed{seed}_interaction"] = dz
            rows.append(
                dict(
                    seed=seed,
                    base_mean_abs_interaction=float(np.abs(db).mean()),
                    conditioned_mean_abs_interaction=float(np.abs(dz).mean()),
                )
            )
        np.savez_compressed(
            stage / "scores.npz",
            image_features=v,
            title_features=t,
            conditioned_embeddings=conditioned,
            blank_embeddings=blank,
            base_all_pairs=base,
            relation_all_pairs=relation,
            combined_all_pairs=combined,
            **deltas,
        )
        predictions = []
        for i, row in enumerate(selected):
            predictions.append(
                dict(
                    id=row["id"],
                    base_prediction=LABELS[int(base[i, i].argmax())],
                    conditional_prediction=LABELS[int(combined[i, i].argmax())],
                    input_text_sha256=digest(row["text"]),
                )
            )
        write_json(
            stage / "report.json",
            dict(
                pair_tests=rows,
                predictions=predictions,
                test_opened=False,
                classification_accuracy=None,
                semantic_relation_accuracy=None,
                evidence_status="insufficient",
                note="Nonzero interaction is necessary but not sufficient for correct semantic relations; no automatic adoption",
            ),
        )
        seal_files(stage)
        print("Six-sample conditioned relation pilot completed; no accuracy claim", flush=True)


def local(study, dataset, output, config_path, global_source):
    config = read_json(config_path)
    previous = Path(global_source)
    verify_files(previous)
    global_plan = read_json(previous / "plan.json")
    original_config = global_plan["config"]
    if config["test_enabled"] is not False or global_plan["test_opened"] is not False:
        raise ValueError("Test must remain closed")
    rows, _, manifest = read_split(dataset, "dev")
    by_id = {r["id"]: r for r in rows}
    inputs = read_json(previous / "inputs.json")
    if manifest["cohort_fingerprint"] != global_plan["cohort"]:
        raise ValueError("Cohort changed")
    for row in inputs:
        current = by_id[row["id"]]
        if current["text"] != row["text"] or file_hash(current["image"]) != row["image_sha256"]:
            raise ValueError("Input changed since global pilot")
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    old_encoder = read_json(previous / "encoder.json")
    for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
        if lock[key] != old_encoder[key]:
            raise ValueError("Encoder changed")
    count = len(inputs) * config["grid_size"] ** 2
    if count > config["maximum_image_encodings"] or config["grid_size"] != 2 or config["batch_size"] != 1:
        raise ValueError("Local pilot budget changed")
    torch.set_num_threads(4)
    with exclusive_output(output) as stage:
        write_json(
            stage / "plan.json",
            dict(
                config=config,
                global_source=str(previous),
                source_scores_sha256=file_hash(previous / "scores.npz"),
                cohort=global_plan["cohort"],
                image_encodings=count,
                text_encodings=0,
                test_opened=False,
                classification_accuracy=None,
                source=file_hash(Path(__file__)),
            ),
        )
        print("Encode at most24 local crops, same frozen encoder, no new text encoding", flush=True)
        encoder = MetaCLIPEncoder(lock, device="cpu")
        vectors, regions = [], []
        for item in inputs:
            with Image.open(by_id[item["id"]]["image"]) as image:
                width, height = image.size
                for row in range(2):
                    for col in range(2):
                        box = (
                            col * width // 2,
                            row * height // 2,
                            (col + 1) * width // 2,
                            (row + 1) * height // 2,
                        )
                        with image.crop(box) as crop:
                            vectors.append(encoder.encode_images([crop])[0])
                        regions.append(
                            dict(
                                id=item["id"], box=list(box), coordinate_system="original_pixels_before_exif"
                            )
                        )
            print("Crops completed:", item["id"], flush=True)
        del encoder
        region_features = np.asarray(vectors).reshape(6, 4, -1)
        with np.load(previous / "scores.npz", allow_pickle=False) as saved:
            ctx, blank = saved["conditioned_embeddings"], saved["blank_embeddings"]
            base = saved["base_all_pairs"].copy()
            global_relation = saved["relation_all_pairs"].copy()
            patches = (
                np.einsum("ird,jcd->ijrc", region_features, ctx)
                - np.einsum("ird,cd->irc", region_features, blank)[:, None]
            )
            region_best = patches.max(2)
            mix = config["local_relation_fraction"]
            relation = (1 - mix) * global_relation + mix * region_best
            gamma = original_config["relation_weight"]
            combined = (1 - gamma) * base + gamma * relation
        np.savez_compressed(
            stage / "scores.npz",
            region_features=region_features,
            patch_affinities=patches,
            relation_all_pairs=relation,
            combined_all_pairs=combined,
        )
        write_json(stage / "regions.json", regions)
        write_json(
            stage / "report.json",
            dict(
                predictions=[
                    dict(
                        id=item["id"],
                        base_prediction=LABELS[int(base[i, i].argmax())],
                        local_conditioned_prediction=LABELS[int(combined[i, i].argmax())],
                    )
                    for i, item in enumerate(inputs)
                ],
                classification_accuracy=None,
                semantic_relation_accuracy=None,
                test_opened=False,
                evidence_status="insufficient",
                note="Local title-conditioned affinities, not verified objects, correspondence or forged-region localization",
            ),
        )
        seal_files(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/fakeddit_v3/relation_pilot_v1.json")
    parser.add_argument("--phase", choices=["global", "local"], default="global")
    parser.add_argument("--global-source")
    args = parser.parse_args()
    if args.phase == "local":
        if not args.global_source:
            parser.error("Local phase requires --global-source")
        local(args.study, args.dataset, args.output, args.config, args.global_source)
    else:
        execute(args.study, args.dataset, args.output, args.config)
