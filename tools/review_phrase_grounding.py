"""Replay region–phrase affinity and add size-matched random-region controls."""

import argparse
from pathlib import Path

import numpy as np

from fakeddit_v3.common import exclusive_output, file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.relations import grounded_class_scores


def execute(pilot, global_source, local_source, output):
    pilot, global_source, local_source = map(Path, (pilot, global_source, local_source))
    for folder in [pilot, global_source, local_source]:
        verify_files(folder)
    plan = read_json(pilot / "plan.json")
    for source in [global_source / "scores.npz", local_source / "scores.npz"]:
        if plan["source_hashes"].get(str(source)) != file_hash(source):
            raise ValueError("Pilot source fingerprint mismatch")
    config = plan["config"]
    with np.load(pilot / "scores.npz", allow_pickle=False) as data:
        saved = {key: data[key] for key in data.files}
    with np.load(global_source / "scores.npz", allow_pickle=False) as data:
        v, ctx, blank = data["image_features"], data["conditioned_embeddings"], data["blank_embeddings"]
        global_relation = data["relation_all_pairs"]
    with np.load(local_source / "scores.npz", allow_pickle=False) as data:
        regions = data["region_features"]
    phrase_blocks, cursor = [], 0
    for sample in config["samples"]:
        count = len(sample["spans"])
        phrase_blocks.append(saved["phrase_embeddings"][cursor : cursor + count])
        cursor += count
    replay = np.zeros((6, 6, 6))
    for i in range(6):
        for j in range(6):
            q, grounding = grounded_class_scores(regions[i], phrase_blocks[j], ctx[j], blank, v[i])
            np.testing.assert_allclose(grounding["affinity"], saved[f"affinity_{i}_{j}"], atol=1e-7)
            np.testing.assert_allclose(grounding["features"], saved[f"features_{i}_{j}"], atol=1e-7)
            np.testing.assert_array_equal(grounding["selected_regions"], saved[f"selected_regions_{i}_{j}"])
            f = config["global_fraction"]
            replay[i, j] = f * global_relation[i, j] + (1 - f) * q
    np.testing.assert_allclose(replay, saved["relation_all_pairs"], atol=1e-7)
    gamma = config["relation_weight"]
    np.testing.assert_allclose(
        (1 - gamma) * saved["base_all_pairs"] + gamma * replay, saved["combined_all_pairs"], atol=1e-7
    )
    controls, summaries = {}, []
    n = np.arange(6)
    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        random_relation = np.zeros((6, 6, 6))
        for i in range(6):
            for j in range(6):
                # Same number of pooled regions, with repeats allowed just as
                # different phrases may select the same highest-affinity region.
                selected = rng.integers(0, regions.shape[1], size=len(phrase_blocks[j]))
                controls[f"selected_{seed}_{i}_{j}"] = selected
                q = regions[i, selected].mean(0) @ (ctx[j] - blank).T
                random_relation[i, j] = f * global_relation[i, j] + (1 - f) * q
        z = (1 - gamma) * saved["base_all_pairs"] + gamma * random_relation
        controls[f"scores_{seed}"] = z
        summaries.append(
            dict(
                seed=seed,
                original_predictions_changed_vs_base=int(
                    np.sum(z[n, n].argmax(1) != saved["base_all_pairs"][n, n].argmax(1))
                ),
                mean_absolute_score_difference_from_guided=float(
                    np.abs(z - saved["combined_all_pairs"]).mean()
                ),
            )
        )
    with exclusive_output(output) as stage:
        np.savez_compressed(stage / "random_controls.npz", **controls)
        write_json(
            stage / "review.json",
            dict(
                pilot=str(pilot),
                pilot_scores_sha256=file_hash(pilot / "scores.npz"),
                source=file_hash(Path(__file__)),
                replayed_pair_matrices=36,
                random_region_controls=summaries,
                random_sampling="uniform_with_replacement_same_phrase_count",
                text_encodings=0,
                image_encodings=0,
                test_opened=False,
                original_predictions_changed_vs_base=read_json(pilot / "report.json")[
                    "original_predictions_changed"
                ],
                semantic_accuracy=None,
                classification_accuracy=None,
                promotion_approved=False,
                limitation="Six exposed examples and provisional assistant observations cannot validate semantic quality or F1 improvement.",
            ),
        )
        seal_files(stage)
    print("Replayed36 region–phrase pair matrices; saved5 matched-size random controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["pilot", "global-source", "local-source", "output"]:
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    execute(args.pilot, args.global_source, args.local_source, args.output)
