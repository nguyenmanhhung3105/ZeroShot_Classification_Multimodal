import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fakeddit_v3.demo import InferenceService, replay
from fakeddit_v3.encoding import SyntheticEncoder, unit
from fakeddit_v3.output import prediction_record, validate_record
from fakeddit_v3.zero_demo import FrozenPromptHead


class ZeroDemoTests(unittest.TestCase):
    def head(self):
        rng = np.random.default_rng(10)
        return FrozenPromptHead(
            {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        )

    def test_two_independent_prompt_spaces_and_contributions(self):
        h = self.head()
        rng = np.random.default_rng(11)
        v, t = [unit(rng.normal(size=(4, 8))) for _ in range(2)]
        for task, n in [("2way", 2), ("6way", 6)]:
            r = h.predict(v, t, task)
            self.assertEqual(r["logits"].shape, (4, n))
            np.testing.assert_allclose(r["logits"], (r["alpha"][:, :, None] * r["branches"]).sum(1))
            with self.assertRaises(TypeError):
                h.predict(v, t, task, labels=[0] * 4)

    def test_binary_record_validates_and_replays_without_model(self):
        r = prediction_record([0.1, 0.2], task="2way", language="en")
        self.assertEqual(r["predicted_name"], "Fake")
        self.assertEqual(r["prediction_status"], "review_required")
        self.assertEqual(replay(r)["execution_mode"], "saved_result")
        r["task"] = "6way"
        with self.assertRaises(ValueError):
            validate_record(r)
        r = prediction_record([1.0, 0.0], task="2way", language="en")
        r["raw_scores"] = [0.99, 0.01]
        with self.assertRaises(ValueError):
            validate_record(r)

    def test_zero_service_uses_requested_task_and_binary_interventions(self):
        service = InferenceService()
        service.zero = True
        service.head = self.head()
        service.encoder = SyntheticEncoder()
        service.mode = "synthetic_demo"
        service.metadata = {"regime": "zero_shot", "method_version": "FAKE-TEST"}
        stream = io.BytesIO()
        Image.new("RGB", (16, 16)).save(stream, format="PNG")
        payload = dict(
            image=base64.b64encode(stream.getvalue()).decode(),
            title="A title with several original words",
            language="en",
            task="2way",
            explain=True,
        )
        r = service.infer(payload)
        self.assertEqual(r["task"], "2way")
        self.assertEqual(len(r["raw_logits"]), 2)
        self.assertEqual(r["evidence"]["target"], r["predicted_label"])
        with patch.object(service.encoder, "encode_images", side_effect=AssertionError("should not encode")):
            payload["task"] = "3way"
            with self.assertRaises(ValueError):
                service.infer(payload)

    def test_output_rejects_taxonomy_display_or_score_tampering(self):
        r = prediction_record([1.0, 0.0], task="2way", language="en")
        r["predicted_name"] = "Fake"
        with self.assertRaises(ValueError):
            validate_record(r)
