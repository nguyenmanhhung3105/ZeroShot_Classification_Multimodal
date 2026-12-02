"""Bounded region–phrase pilot reusing verified image and conditional caches."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.common import (
    exclusive_output,
    file_hash,
    read_json,
    seal_files,
    verify_files,
    write_json,
)
from fakeddit_v3.relations import (
    cross_difference,
    derangement,
    grounded_class_scores,
    interaction_summary,
    reviewed_phrases,
)


def prepare(global_source, local_source, config):
    global_source, local_source = Path(global_source), Path(local_source)
    verify_files(global_source)
    verify_files(local_source)
    gp, lp = read_json(global_source / "plan.json"), read_json(local_source / "plan.json")
    inputs = read_json(global_source / "inputs.json")
    if (
        config["test_enabled"] is not False
        or gp["test_opened"] is not False
        or lp["test_opened"] is not False
        or gp["cohort"] != lp["cohort"]
        or lp["source_scores_sha256"] != file_hash(global_source / "scores.npz")
        or config["image_encodings"] != 0
    ):
        raise ValueError("Frozen compatible dev-only sources required")
    if not 0 <= config["global_fraction"] <= 1 or not 0 <= config["relation_weight"] <= 1:
        raise ValueError("Invalid fusion weights")
    if len(inputs) != 6 or [x["id"] for x in inputs] != [x["id"] for x in config["samples"]]:
        raise ValueError("Six original sample identities/order required")
    records, texts = [], []
    for sample, original in zip(config["samples"], inputs, strict=True):
        if original["text"] != sample["text"]:
            raise ValueError("Original title changed")
        phrases = reviewed_phrases(sample["text"], sample["spans"], sample["protected_spans"])
        records.append(phrases)
        texts.extend(x["text"] for x in phrases)
    if len(texts) > config["maximum_text_encodings"]:
        raise ValueError("Text budget exceeded")
    return inputs, records, texts, gp


def execute(global_source, local_source, config_path, output, encoder_factory=None):
    config = read_json(config_path)
    inputs, records, texts, gp = prepare(global_source, local_source, config)
    global_source, local_source = Path(global_source), Path(local_source)
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    for source in [global_source, local_source]:
        # Local pilot reuses the exact global encoder and records its identity in its plan.
        metadata_path = source / "encoder.json"
        metadata = (
            read_json(metadata_path) if metadata_path.exists() else read_json(global_source / "encoder.json")
        )
        for key in ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "preprocessing"]:
            if lock[key] != metadata[key]:
                raise ValueError("Encoder identity mismatch")
    if encoder_factory is None:
        from fakeddit_v3.encoding import MetaCLIPEncoder

        def encoder_factory():
            return MetaCLIPEncoder(lock, device="cpu")

    with exclusive_output(output) as stage:
        started = time.perf_counter()
        write_json(
            stage / "plan.json",
            dict(
                config=config,
                cohort=gp["cohort"],
                text_encodings=len(texts),
                image_encodings=0,
                test_opened=False,
                labels_used=False,
                prior_exposed_samples=True,
                source_hashes={
                    str(p): file_hash(p)
                    for p in [
                        global_source / "scores.npz",
                        local_source / "scores.npz",
                        Path(config_path),
                        Path(__file__),
                        Path("src/fakeddit_v3/relations.py"),
                    ]
                },
                classification_accuracy=None,
                semantic_accuracy=None,
            ),
        )
        print(f"Encode {len(texts)} reviewed phrases; reuse24 crop vectors; test closed", flush=True)
        torch.set_num_threads(4)
        encoder = encoder_factory()
        embeddings = np.concatenate([encoder.encode_texts(texts[i : i + 4]) for i in range(0, len(texts), 4)])
        write_json(stage / "encoder.json", encoder.metadata)
        del encoder
        with np.load(global_source / "scores.npz", allow_pickle=False) as data:
            v, ctx, blank = data["image_features"], data["conditioned_embeddings"], data["blank_embeddings"]
            base, global_relation = data["base_all_pairs"], data["relation_all_pairs"]
        with np.load(local_source / "scores.npz", allow_pickle=False) as data:
            regions = data["region_features"]
        boxes = read_json(local_source / "regions.json")
        if len(boxes) != 24 or any(
            boxes[4 * i + k]["id"] != inputs[i]["id"] for i in range(6) for k in range(4)
        ):
            raise ValueError("Region order/identity mismatch")
        phrase_blocks, cursor = [], 0
        for spans in records:
            phrase_blocks.append(embeddings[cursor : cursor + len(spans)])
            cursor += len(spans)
        relation = np.zeros((6, 6, 6))
        arrays = dict(phrase_embeddings=embeddings)
        alignments = []
        for i in range(6):
            for j in range(6):
                local_scores, grounding = grounded_class_scores(
                    regions[i], phrase_blocks[j], ctx[j], blank, v[i]
                )
                relation[i, j] = (
                    config["global_fraction"] * global_relation[i, j]
                    + (1 - config["global_fraction"]) * local_scores
                )
                arrays[f"affinity_{i}_{j}"] = grounding["affinity"]
                arrays[f"features_{i}_{j}"] = grounding["features"]
                arrays[f"selected_regions_{i}_{j}"] = grounding["selected_regions"]
                if i == j:
                    alignments.append(
                        dict(
                            id=inputs[i]["id"],
                            phrases=[
                                dict(
                                    **span,
                                    selected_box=boxes[4 * i + int(k)]["box"],
                                    coordinate_system="original_pixels_before_exif",
                                    cosine=float(best),
                                    global_cosine=float(glob),
                                    interpretation="affinity only; not verified semantic grounding",
                                )
                                for span, k, best, glob in zip(
                                    records[j],
                                    grounding["selected_regions"],
                                    grounding["best_affinities"],
                                    grounding["global_affinities"],
                                    strict=True,
                                )
                            ],
                        )
                    )
        gamma = config["relation_weight"]
        combined = (1 - gamma) * base + gamma * relation
        summaries = []
        n = np.arange(6)
        for seed in config["seeds"]:
            perm = derangement([x["id"] for x in inputs], seed)
            delta = cross_difference(
                combined[n, n], combined[n, perm], combined[perm, n], combined[perm, perm]
            )
            stats = interaction_summary(
                dict(
                    original=combined[n, n],
                    title_swapped=combined[n, perm],
                    image_swapped=combined[perm, n],
                    interaction=delta,
                )
            )
            summaries.append(dict(seed=seed, **stats))
            arrays[f"permutation_{seed}"] = perm
            arrays[f"interaction_{seed}"] = delta
        np.savez_compressed(
            stage / "scores.npz",
            **arrays,
            base_all_pairs=base,
            relation_all_pairs=relation,
            combined_all_pairs=combined,
        )
        write_json(stage / "alignments.json", alignments)
        write_json(
            stage / "report.json",
            dict(
                original_predictions_changed=int(np.sum(combined[n, n].argmax(1) != base[n, n].argmax(1))),
                pair_audits=summaries,
                classification_accuracy=None,
                semantic_accuracy=None,
                evidence_status="insufficient",
                predictions=combined[n, n].argmax(1).tolist(),
                latency_seconds_including_model_initialization=time.perf_counter() - started,
                note="Six prior-exposed samples. No accuracy, authenticity, or semantic validation claim.",
            ),
        )
        seal_files(stage)
        print("Phrase pilot complete; replayable affinities and original-pixel boxes saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-source", required=True)
    parser.add_argument("--local-source", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    execute(args.global_source, args.local_source, args.config, args.output)
