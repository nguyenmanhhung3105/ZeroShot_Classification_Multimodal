import unittest

import numpy as np
from PIL import Image

from fakeddit_v3.encoding import SyntheticEncoder, unit
from fakeddit_v3.views import full_frame, predict_full_frame


class FullFrameTests(unittest.TestCase):
    def test_candidate_keeps_independent_statuses_and_rejects_wrong_assets(self):
        encoder = SyntheticEncoder()
        encoder.metadata = {
            k: "synthetic"
            for k in [
                "checkpoint_sha256",
                "tokenizer_files",
                "model_config_sha256",
                "preprocessing",
                "context_length",
            ]
        }
        rng = np.random.default_rng(11)
        p = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        p["names"] = p["image"].copy()
        p["metadata"] = dict(identity=dict(encoder=encoder.metadata.copy()), fingerprint="fake-prototypes")
        image = Image.new("RGB", (8, 4), "red")
        result = predict_full_frame(image, "five words are present here", encoder, p, "en")
        self.assertEqual(result["method_version"], "fakeddit-zero-full-frame-v1")
        self.assertEqual(result["execution_mode"], "synthetic_demo")
        self.assertEqual(result["prediction_status"], "review_required")
        self.assertEqual(result["evidence_status"], "not_computed")
        self.assertIsNone(result["calibrated_scores"])
        self.assertAlmostEqual(
            sum(result["branch_contributions"]), result["raw_logits"][result["predicted_label"]], places=6
        )
        p["metadata"]["identity"]["encoder"]["checkpoint_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            predict_full_frame(image, "five words are present here", encoder, p, "en")

    def test_preserves_corners_and_reports_original_coordinates(self):
        image = Image.new("RGB", (8, 4), "red")
        view, meta = full_frame(image, 8)
        self.assertEqual(view.size, (8, 8))
        self.assertEqual(meta["original_box"], [0, 0, 8, 4])
        self.assertEqual(meta["content_box"], [0, 2, 8, 6])
        self.assertEqual(view.getpixel((0, 0)), (128, 128, 128))
        self.assertEqual(view.getpixel((0, 2)), (255, 0, 0))
        self.assertEqual(view.getpixel((7, 5)), (255, 0, 0))
        self.assertEqual(meta["center_square_retained_fraction"], 0.5)
        self.assertEqual(image.size, (8, 4))
