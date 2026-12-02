import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fakeddit_v3.encoding import unit
from fakeddit_v3.evidence import explain
from fakeddit_v3.refined_head import RefinedZeroHead, load_refined_head


class RefinedEvidenceTests(unittest.TestCase):
    def test_changed_recipe_rejected_before_loading_reference(self):
        from fakeddit_v3.common import read_json

        config = read_json("configs/fakeddit_v3/zero_candidate_v3.json")
        config["six_way"]["memory_beta"] = 60
        with (
            patch("fakeddit_v3.refined_head.read_json", return_value=config),
            patch("fakeddit_v3.refined_head.feature_block") as load,
        ):
            with self.assertRaisesRegex(ValueError, "Unsupported reference recipe"):
                load_refined_head("unused", "unused")
            load.assert_not_called()

    def test_last_slow_call_marks_budget_exceeded(self):
        clock = [0.0]
        calls = [0]

        def predictor(img, text):
            calls[0] += 1
            if calls[0] == 3:
                clock[0] = 2.0
            return dict(logits=np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0]))

        with patch("fakeddit_v3.evidence.time.perf_counter", side_effect=lambda: clock[0]):
            out = explain(
                predictor,
                Image.new("RGB", (8, 8)),
                "A title here",
                "en",
                budget=3,
                seconds=1,
                rules=dict(grid_size=2),
            )
        self.assertIn("EXPLANATION_BUDGET_EXCEEDED", out["evidence_reason_codes"])
        self.assertEqual(out["evidence_status"], "insufficient")

    def test_multiple_controls_are_unique_and_budgeted(self):
        def predictor(img, text):
            return dict(logits=np.array([np.asarray(img).mean() / 255, 0, 0, 0, 0, 0]))

        out = explain(
            predictor,
            Image.new("RGB", (20, 20), "white"),
            "A title that stays here",
            "en",
            budget=17,
            rules=dict(grid_size=2, controls_per_intervention=3),
        )
        self.assertEqual(out["evaluations"], 17)
        for pair in {r["pair"] for r in out["interventions"]}:
            rows = [r for r in out["interventions"] if r["pair"] == pair]
            controls = [r for r in rows if r["control"]]
            coords = [tuple(r[k] for k in ["x1", "y1", "x2", "y2"]) for r in controls]
            self.assertEqual(len(set(coords)), 3)
            self.assertNotIn(tuple(rows[0][k] for k in ["x1", "y1", "x2", "y2"]), coords)

    def test_nonlinear_head_has_estimator_not_modality_contributions(self):
        rng = np.random.default_rng(2)
        state = dict(
            anchors=unit(rng.normal(size=(6, 16))),
            teacher_anchors=unit(rng.normal(size=(6, 16))),
            memory=unit(rng.normal(size=(300, 16))).reshape(6, 50, 16),
        )
        head = RefinedZeroHead(state, unit(rng.normal(size=(30, 16))), np.ones((30, 6)) / 6)
        result = head.predict(unit(rng.normal(size=(2, 8))), unit(rng.normal(size=(2, 8))))
        np.testing.assert_allclose(result["estimator_contributions"].sum(1), result["scores"])
        self.assertNotIn("alpha", result)
        self.assertNotIn("branches", result)
        np.testing.assert_array_equal(result["logits"].argmax(1), result["scores"].argmax(1))
        weights = np.linspace(0.5, 2, 30)
        weighted = RefinedZeroHead(
            state, head.reference, head.assignments, reference_weights=weights, refined_weight=0.5
        )
        v, t = [unit(rng.normal(size=(2, 8))) for _ in range(2)]
        z = weighted.predict(v, t)
        np.testing.assert_allclose(z["scores"].sum(1), 1)
        np.testing.assert_allclose(z["estimator_contributions"].sum(1), z["scores"])
        scaled = RefinedZeroHead(
            state, head.reference, head.assignments, reference_weights=weights * 3, refined_weight=0.5
        )
        np.testing.assert_allclose(scaled.predict(v, t)["scores"], z["scores"])
        with self.assertRaises(ValueError):
            RefinedZeroHead(state, head.reference, head.assignments, reference_weights=np.zeros(30)).predict(
                v, t
            )
