import unittest
from unittest.mock import patch

import numpy as np

from fakeddit_v3.encoding import unit
from fakeddit_v3.legacy_fusion import batch_stata
from fakeddit_v3.refined_head import RepairedMemoryHead
from fakeddit_v3.zero_adapt import predict_proxy_memory
from fakeddit_v3.zero_context import ContextualZeroHead


class ZeroContextTests(unittest.TestCase):
    def test_unfitted_review_policy_is_not_low_prediction_score(self):
        from fakeddit_v3.output import prediction_record

        record = prediction_record(np.array([20.0, 0.0]), task="2way", language="en")
        self.assertEqual(record["prediction_status"], "review_required")
        self.assertIn("REVIEW_THRESHOLD_NOT_FITTED", record["prediction_reason_codes"])
        self.assertNotIn("LOW_CONFIDENCE", record["prediction_reason_codes"])

    def test_bounded_decision_margin_does_not_explain_log_floor(self):
        from PIL import Image

        from fakeddit_v3.evidence import explain

        text = "One two three four"

        def predictor(image, title):
            p = np.array([1.0, 0.0]) if title == text else np.array([0.25, 0.75])
            return dict(scores=p, logits=np.log(np.maximum(p, 1e-300)))

        result = explain(
            predictor,
            Image.new("RGB", (8, 8)),
            text,
            "en",
            spans=[(0, 3)],
            budget=5,
            rules=dict(grid_size=1, score_space="decision_score", score_kind="fixed_rival_margin"),
        )
        record = next(r for r in result["interventions"] if r["kind"] == "text" and not r["control"])
        self.assertAlmostEqual(record["delta"], 1.5)
        self.assertEqual(record["score_space"], "decision_score")
        self.assertIsNone(result["branch_contributions"])

    def test_float32_zero_posterior_still_has_finite_logits(self):
        rng = np.random.default_rng(1)
        v, t = [unit(rng.normal(size=(1, 8))) for _ in range(2)]
        head = ContextualZeroHead(None, unit(rng.normal(size=(2, 16))), "2way")
        state = dict(
            prior=np.array([[0.5, 0.5]], dtype=np.float32),
            posterior=np.array([[1.0, 0.0]], dtype=np.float32),
            groups=np.array([0]),
            fallback_rows=[],
        )
        with patch("fakeddit_v3.zero_context.batch_stata", return_value=state):
            result = head.predict_batch(v, t)
        self.assertTrue(np.isfinite(result["logits"]).all())
        self.assertEqual(result["logits"].argmax(1)[0], 0)

    def test_explicit_200_memory_matches_class_means_and_rejects_wrong_count(self):
        rng = np.random.default_rng(41)
        v, t = [unit(rng.normal(size=(5, 8))) for _ in range(2)]
        state = dict(
            anchors=unit(rng.normal(size=(6, 16))),
            teacher_anchors=unit(rng.normal(size=(6, 16))),
            memory=unit(rng.normal(size=(1200, 16))).reshape(6, 200, 16),
        )
        p = predict_proxy_memory(v, t, state, memory_count=200, memory_weight=0.5)
        result = RepairedMemoryHead(state).predict(v, t)
        np.testing.assert_allclose(result["scores"], p["scores"])
        np.testing.assert_allclose(result["estimator_contributions"].sum(1), p["scores"])
        np.testing.assert_allclose(RepairedMemoryHead(state).predict(v[:1], t[:1])["scores"], p["scores"][:1])
        with self.assertRaises(ValueError):
            predict_proxy_memory(v, t, state)

    def test_binary_context_is_rerun_and_singleton_exposes_fallback(self):
        rng = np.random.default_rng(19)
        v, t = [unit(rng.normal(size=(9, 8))) for _ in range(2)]
        anchors = unit(rng.normal(size=(2, 16)))
        head = ContextualZeroHead(None, anchors, "2way", batch_size=9)
        with patch("fakeddit_v3.zero_context.batch_stata", wraps=batch_stata) as run:
            a = head.predict_pair(v[:1], t[:1], v[1:], t[1:])
            head.predict_pair(-v[:1], t[:1], v[1:], t[1:])
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0].shape, (9, 16))
        self.assertEqual(a["adaptation_status"], "adapted")
        np.testing.assert_allclose(a["scores"].sum(), 1, atol=1e-5)
        fallback = head.predict_pair(v[:1], t[:1], v[:0], t[:0])
        self.assertEqual(fallback["adaptation_status"], "fallback_no_context")
        with self.assertRaises(TypeError):
            head.predict_batch(v, t, labels=np.zeros(9))

    def test_likelihood_temperature_is_not_confidence_scaling(self):
        rng = np.random.default_rng(24)
        x = unit(rng.normal(size=(12, 6)))
        a = unit(rng.normal(size=(2, 6)))
        from fakeddit_v3.legacy_fusion import stata

        _, p = stata(x, a, max_iter=1, likelihood_temperature=25)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        with self.assertRaises(ValueError):
            stata(x, a, likelihood_temperature=0)
