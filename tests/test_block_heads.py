import tempfile
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import (
    branch_contributions,
    export_fixed_head,
    fit_block_head,
    fit_prompt_prior,
    fit_semantic_covariance,
    fit_shared_covariance,
    prior_objective,
    support_scaling,
)
from fakeddit_v3.encoding import unit
from fakeddit_v3.head_trials import predict_affine


class BlockHeadTests(unittest.TestCase):
    def test_shared_semantic_rule_preserves_existing_binary_and_six_coefficients(self):
        rng = np.random.default_rng(53)
        v, t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        x = probe_features(v, t, "vtr_raw")
        for count in [2, 6]:
            y = np.arange(24) % count
            anchors = unit(rng.normal(size=(count, 8)))
            a, _ = fit_prompt_prior(v, t, y, 1, 30, anchors, anchors)
            b = fit_shared_covariance(v, t, y, 0.7, "block_rms_relation_half")
            scale = predict_affine(a, x).std(1).mean() / max(predict_affine(b, x).std(1).mean(), 1e-6)
            actual = fit_semantic_covariance(v, t, y, 1, anchors, anchors)
            np.testing.assert_array_equal(actual["weight"], 0.9 * a["weight"] + 0.1 * scale * b["weight"])
            np.testing.assert_array_equal(actual["bias"], 0.9 * a["bias"] + 0.1 * scale * b["bias"])

    def test_covariance_woodbury_matches_explicit_inverse(self):
        rng = np.random.default_rng(71)
        v, t = [unit(rng.normal(size=(18, 3))) for _ in range(2)]
        y = np.tile(np.arange(6), 3)
        model = fit_shared_covariance(v, t, y, 0.3, "raw")
        x = probe_features(v, t, "vtr_raw")
        means = np.array([x[y == c].mean(0) for c in range(6)])
        residual = x - means[y]
        covariance = residual.T @ residual / (len(y) - 6)
        tau = np.trace(covariance) / x.shape[1]
        expected = means @ np.linalg.inv(0.7 * covariance + 0.3 * tau * np.eye(x.shape[1]))
        # Centering changes a class-common affine score, which cancels in all
        # class margins; compare in the same gauge rather than raw coefficients.
        np.testing.assert_allclose(
            model["weight"] - model["weight"].mean(0), expected - expected.mean(0), atol=1e-8
        )
        expected_bias = -0.5 * np.sum(means * expected, axis=1)
        np.testing.assert_allclose(
            model["bias"] - model["bias"].mean(), expected_bias - expected_bias.mean(), atol=1e-8
        )

    def test_prompt_prior_gradient_and_zero_prior_control(self):
        from scipy.optimize import check_grad

        rng = np.random.default_rng(11)
        x = rng.normal(size=(12, 3))
        y = np.tile(np.arange(6), 2)
        prior = rng.normal(size=(3, 6))
        theta = rng.normal(size=24)
        difference = check_grad(
            lambda z: prior_objective(z, x, y, prior, 0.2)[0],
            lambda z: prior_objective(z, x, y, prior, 0.2)[1],
            theta,
        )
        self.assertLess(difference, 1e-5)
        v, t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        y = np.tile(np.arange(6), 4)
        anchors = unit(rng.normal(size=(6, 8)))
        model, _ = fit_prompt_prior(v, t, y, 1, 0, anchors, anchors)
        original, _ = fit_block_head(v, t, y, 1, "block_rms_relation_half")
        raw = probe_features(v, t, "vtr_raw")
        np.testing.assert_allclose(predict_affine(model, raw), predict_affine(original, raw), atol=2e-4)

    def test_fold_replay_branch_sum_and_query_labels_are_not_inputs(self):
        rng = np.random.default_rng(11)
        v, t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        y = np.tile(np.arange(6), 4)
        qv, qt = [unit(rng.normal(size=(12, 8))) for _ in range(2)]
        for method in ["coordinate_std", "block_rms", "block_rms_relation_half"]:
            model, scaling = fit_block_head(v, t, y, 1, method)
            z = predict_affine(model, probe_features(qv, qt, "vtr_raw"))
            serving = export_fixed_head(model, 8).predict(qv, qt)
            np.testing.assert_allclose(serving["logits"], z, atol=2e-5)
            np.testing.assert_array_equal(serving["logits"].argmax(1), z.argmax(1))
            np.testing.assert_allclose(branch_contributions(model, qv, qt).sum(1), z)
            self.assertTrue(np.isfinite(scaling["scale"]).all())
            with tempfile.TemporaryDirectory() as folder:
                p = Path(folder) / "weights.npz"
                np.savez_compressed(p, **model)
                with np.load(p, allow_pickle=False) as saved:
                    np.testing.assert_allclose(z, predict_affine(saved, probe_features(qv, qt, "vtr_raw")))

    def test_zero_variance_is_finite_and_scaling_uses_only_support(self):
        v = t = np.tile(np.array([[1.0, 0.0, 0.0]]), (12, 1))
        s = support_scaling(v, t, "coordinate_std")
        self.assertTrue(np.all(s["scale"] > 0))
        with self.assertRaises(ValueError):
            support_scaling(v, t, "unknown")
