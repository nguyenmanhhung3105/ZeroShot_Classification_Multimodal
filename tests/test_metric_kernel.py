"""Dense-matrix oracle and replay tests for experimental support metric."""

import unittest

import numpy as np

from fakeddit_v3.metric_kernel import _apply, angular_kernel, fit_margin, fit_reference, metric_state, predict


class MetricKernelTests(unittest.TestCase):
    def test_dense_inverse_and_query_independence(self):
        rng = np.random.default_rng(92)
        for count in [2, 6]:
            y = np.repeat(np.arange(count), np.arange(count) + 4)
            v, t = rng.normal(size=(2, len(y), 8))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            t /= np.linalg.norm(t, axis=1, keepdims=True)
            ref = fit_reference(v, t, y, balance=True)
            q = rng.normal(size=(3, ref["reference"].shape[1]))
            for shrink in [0.1, 0.7, 1.0]:
                state = metric_state(ref, shrink)
                r = state["residual"]
                tau = max(float(np.sum(r * r) / r.shape[1]), 1e-12)
                covariance = shrink * tau * np.eye(r.shape[1]) + (1 - shrink) * r.T @ r
                expected = np.linalg.solve(covariance, q.T).T * shrink * tau
                np.testing.assert_allclose(_apply(q, state), expected, atol=1e-10)
                k = angular_kernel(ref, state, ref["reference"], 2.0)
                np.testing.assert_allclose(k, k.T, atol=1e-10)
                np.testing.assert_allclose(np.diag(k), 1.0, atol=1e-10)
                self.assertGreaterEqual(np.linalg.eigvalsh(k).min(), -1e-9)
                cross = angular_kernel(ref, state, q, 2.0)
                np.testing.assert_allclose(cross[:1], angular_kernel(ref, state, q[:1], 2.0))

    def test_saved_coefficients_and_label_free_prediction(self):
        rng = np.random.default_rng(73)
        v, t = rng.normal(size=(2, 24, 8))
        y = np.repeat(np.arange(6), 4)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        ref = fit_reference(v, t, y)
        state = metric_state(ref, 0.7)
        gram = angular_kernel(ref, state, ref["reference"], 1.0)
        model = fit_margin(gram, y, 1.0)
        model.update(shrinkage=np.array(0.7), gamma=np.array(1.0))
        z = predict(ref, model, v, t)
        np.testing.assert_allclose(z, gram @ model["coef"] + model["bias"])
        np.testing.assert_allclose(z[:1], predict(ref, model, v[:1], t[:1]))
        with self.assertRaises(ValueError):
            metric_state(ref, 0)
        with self.assertRaises(ValueError):
            angular_kernel(ref, state, np.full((1, 33), np.nan), 1)
