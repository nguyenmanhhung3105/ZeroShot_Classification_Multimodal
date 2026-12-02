import unittest

import numpy as np

from tools.try_quality_sensitivity import matched_removal, subset_metrics


class QualitySensitivityTests(unittest.TestCase):
    def test_artifact_evaluation_replay_is_read_only_and_preserves_id_order(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fakeddit_v3.common import read_json, seal_files, write_json
        from tools.try_quality_sensitivity import execute
        from tools.try_quality_sensitivity import review as replay_review

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, review, gallery = [root / k for k in ["source", "review", "gallery"]]
            for p in [source, review, gallery]:
                p.mkdir()
            ids = [f"d{i}" for i in range(12)]
            y = np.tile(np.arange(6), 2)
            seeds = [11, 23, 37, 53, 71]
            write_json(
                source / "plan.json",
                dict(cohort="fake", dev_ids=ids, test_opened=False, support={}, config=dict(seeds=seeds)),
            )
            write_json(source / "truth.json", dict(ids=ids, dev_labels=y.tolist()))
            write_json(
                review / "subsets.json",
                dict(strict_reviewed_ids=["d0"], broad_policy_sensitive_ids=["d0", "d1"]),
            )
            write_json(gallery / "plan.json", dict(cohort="fake"))
            write_json(
                gallery / "records.json",
                [dict(id=i, flags=["SOLID_IMAGE"] if i == "d0" else []) for i in ids],
            )
            scores = {}
            for name in ["metaclip2", "openai_clip_l14"]:
                for task in ["2way", "6way"]:
                    label = y if task == "6way" else (y > 0).astype(int)
                    z = np.eye(6 if task == "6way" else 2)[label]
                    scores[f"{name}_zero_{task}_weighted_vt"] = z
                    for seed in seeds:
                        scores[
                            f"{name}_few_{task}_semantic_covariance_C{100 if task == '6way' else 1}_seed{seed}"
                        ] = z
            np.savez_compressed(source / "scores.npz", **scores)
            for p in [source, review, gallery]:
                seal_files(p)
            with (
                patch("tools.try_quality_sensitivity.SOURCE", source),
                patch("tools.try_quality_sensitivity.REVIEW", review),
                patch("tools.try_quality_sensitivity.GALLERY", gallery),
            ):
                result = execute(root / "result")
                self.assertEqual(result["records"], 96)
                self.assertEqual(replay_review(root / "result")["metric_replays"], 96)
                self.assertEqual(read_json(root / "result/subset_identity.json")["strict_reviewed"]["n"], 11)
                with np.load(root / "result/scores.npz") as saved:
                    for key, value in scores.items():
                        np.testing.assert_array_equal(saved[key], value)
                with self.assertRaises(FileExistsError):
                    execute(root / "result")
            self.assertEqual(read_json(source / "truth.json")["dev_labels"], y.tolist())

    def test_filter_changes_only_evaluation_population_not_predictions(self):
        y = np.tile(np.arange(6), 2)
        z = np.eye(6)[y].copy()
        z[0] = np.eye(6)[1]
        saved = z.copy()
        full = subset_metrics(y, z, np.ones(12, dtype=bool))
        mask = np.arange(12) != 0
        clean = subset_metrics(y, z, mask)
        self.assertLess(full["macro_f1"], 1)
        self.assertEqual(clean["macro_f1"], 1)
        np.testing.assert_array_equal(saved, z)
        with self.assertRaises(ValueError):
            subset_metrics(y, z, np.zeros(12, dtype=bool))

    def test_random_removal_matches_class_counts_without_replacing_support(self):
        ids = [f"t{i}" for i in range(8)]
        y = np.repeat([0, 1], 4)
        actual, control = matched_removal(ids, y, {"t0", "t4", "not-in-support"}, 11)
        self.assertEqual(actual, ["t0", "t4"])
        self.assertEqual(len(control), 2)
        self.assertFalse(set(control) & set(actual))
        lookup = dict(zip(ids, y, strict=True))
        self.assertEqual(sorted(lookup[i] for i in actual), sorted(lookup[i] for i in control))
        self.assertEqual(matched_removal(ids, y, set(), 11), ([], []))
        self.assertEqual((actual, control), matched_removal(ids, y, {"t0", "t4", "not-in-support"}, 11))
