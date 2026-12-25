"""CPU-only occlusion effects with known answers, never model weights."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fakeddit_v3.demo_explanation import explanation_options
from fakeddit_v3.occlusion import explain_occlusion


class OcclusionTests(unittest.TestCase):
    def prediction(self, image, title):
        score = float(np.asarray(image)[:, :, 0].mean()) + (2 if "café" in title else 0)
        return {"logits": np.array([score, -score])}

    def test_all_grids_cover_original_once_and_measure_both_labels(self):
        image = Image.new("RGB", (43, 29), (200, 0, 0))
        title = "🙂 café ici"
        for grid in (4, 6, 8):
            with self.subTest(grid=grid):
                initial = self.prediction(image, title)
                result = explain_occlusion(self.prediction, image, title, initial, grid=grid)
                self.assertTrue(result["complete"])
                self.assertEqual(result["evaluations"], 1 + grid * grid + 3)
                coverage = np.zeros((29, 43), dtype=int)
                for row in result["interventions"]:
                    before, after = np.array(row["logits_before"]), np.array(row["logits_after"])
                    self.assertAlmostEqual(row["delta"], (before - after)[result["target"]])
                    if row["kind"] == "image":
                        coverage[row["y1"] : row["y2"], row["x1"] : row["x2"]] += 1
                        self.assertGreater(row["delta"], 0)
                        self.assertLess((before - after)[1], 0)
                    else:
                        self.assertEqual(title[row["start"] : row["end"]], row["text"])
                np.testing.assert_array_equal(coverage, 1)
                word = next(r for r in result["interventions"] if r.get("text") == "café")
                self.assertAlmostEqual(word["delta"], 2)
                self.assertEqual(image.getpixel((0, 0)), (200, 0, 0))

    def test_timeout_preserves_measured_rows_not_fake_zero_cells(self):
        image = Image.new("RGB", (32, 24), "red")
        now = [0]

        def prediction(image, title):
            now[0] += 3
            return self.prediction(image, title)

        with patch("fakeddit_v3.occlusion.time.monotonic", side_effect=lambda: now[0]):
            result = explain_occlusion(
                prediction, image, "café ici", self.prediction(image, "café ici"), seconds=2
            )
        self.assertFalse(result["complete"])
        self.assertEqual(len(result["interventions"]), 1)
        self.assertGreater(result["planned_evaluations"], result["evaluations"])

    def test_grouping_is_bounded_and_full_title_is_not_deleted(self):
        image = Image.new("RGB", (3, 2), "red")
        for title in ["single", " ".join("word" + str(i) for i in range(100))]:
            result = explain_occlusion(self.prediction, image, title, self.prediction(image, title), grid=8)
            words = [r for r in result["interventions"] if r["kind"] == "text"]
            self.assertLessEqual(len(words), 24)
            if title == "single":
                self.assertEqual(len(words), 0)
            self.assertTrue(result["complete"])

    def test_failed_measurement_does_not_claim_timeout_or_fabricate_rows(self):
        image = Image.new("RGB", (32, 24), "red")

        def failed(image, title):
            raise RuntimeError("fixture encoder failure")

        result = explain_occlusion(failed, image, "two words", self.prediction(image, "two words"))
        self.assertFalse(result["complete"])
        self.assertEqual(result["interventions"], [])
        self.assertIn("EXPLANATION_MEASUREMENT_FAILED", result["evidence_reason_codes"])
        self.assertNotIn("EXPLANATION_BUDGET_EXCEEDED", result["evidence_reason_codes"])

    def test_options_reject_invalid_and_boolean_grid(self):
        for grid in [True, 5, 9, "6"]:
            with self.assertRaises(ValueError):
                explanation_options({"occlusion_grid": grid}, "title")
        self.assertEqual(explanation_options({}, "title")["occlusion_grid"], 6)
        with self.assertRaises(ValueError):
            explanation_options({"text_group_size": True}, "title")
