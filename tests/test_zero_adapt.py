import unittest

import numpy as np
from scipy.special import softmax

from fakeddit_v3.encoding import unit
from fakeddit_v3.zero_adapt import (
    fit_proxy,
    fit_score_prior,
    predict_proxy_graph,
    predict_proxy_memory,
    predict_refined_memory,
)


class ZeroAdaptTests(unittest.TestCase):
    def test_refined_memory_remains_inductive(self):
        rng = np.random.default_rng(25)
        v, t = [unit(rng.normal(size=(7, 8))) for _ in range(2)]
        state = dict(
            anchors=unit(rng.normal(size=(6, 16))),
            teacher_anchors=unit(rng.normal(size=(6, 16))),
            memory=unit(rng.normal(size=(300, 16))).reshape(6, 50, 16),
        )
        reference = unit(rng.normal(size=(35, 16)))
        assignments = softmax(rng.normal(size=(35, 6)), axis=1)
        z = predict_refined_memory(v, t, state, reference, assignments)["scores"]
        np.testing.assert_allclose(z.sum(1), 1)
        np.testing.assert_allclose(
            predict_refined_memory(v[:1], t[:1], state, reference, assignments)["scores"], z[:1]
        )
        np.testing.assert_allclose(
            predict_refined_memory(v[::-1], t[::-1], state, reference, assignments)["scores"], z[::-1]
        )
        np.testing.assert_allclose(
            predict_refined_memory(v, t, state, reference, assignments, refined_weight=0)["scores"],
            predict_proxy_memory(v, t, state)["scores"],
        )
        with self.assertRaises(TypeError):
            predict_refined_memory(v, t, state, reference, assignments, labels=np.zeros(7))
        with self.assertRaises(ValueError):
            predict_refined_memory(v, t, state, reference, assignments * 2)

    def test_memory_is_inductive_and_rejects_invalid_state(self):
        rng = np.random.default_rng(17)
        v, t = [unit(rng.normal(size=(7, 8))) for _ in range(2)]
        state = dict(
            anchors=unit(rng.normal(size=(6, 16))),
            teacher_anchors=unit(rng.normal(size=(6, 16))),
            memory=unit(rng.normal(size=(300, 16))).reshape(6, 50, 16),
        )
        z = predict_proxy_memory(v, t, state)["scores"]
        np.testing.assert_allclose(z.sum(1), 1)
        np.testing.assert_allclose(predict_proxy_memory(v[:1], t[:1], state)["scores"], z[:1])
        np.testing.assert_allclose(predict_proxy_memory(v[::-1], t[::-1], state)["scores"], z[::-1])
        with self.assertRaises(TypeError):
            predict_proxy_memory(v, t, state, labels=np.zeros(7))
        with self.assertRaises(ValueError):
            predict_proxy_memory(v, t, state, memory_weight=1.1)
        with self.assertRaises(ValueError):
            predict_proxy_memory(v, t, dict(state, memory=state["memory"] * 2))

    def test_inductive_mixture_has_no_query_batch_dependency(self):
        from fakeddit_v3.graph_reference import fit_graph
        from fakeddit_v3.legacy_fusion import paired_space

        rng = np.random.default_rng(10)
        v, t = [unit(rng.normal(size=(40, 8))) for _ in range(2)]
        ai, at = [unit(rng.normal(size=(6, 8))) for _ in range(2)]
        x, anchors = paired_space(v, t, ai, at)
        prior = fit_score_prior(x @ anchors.T, np.ones(6) / 6, 0.1)
        graph = fit_graph(x, anchors, class_affinities=softmax((x @ anchors.T) / 0.1 + prior["bias"], axis=1))
        proxy = {"anchors": anchors}
        z = predict_proxy_graph(v, t, proxy, graph, prior)["scores"]
        np.testing.assert_allclose(z.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(
            predict_proxy_graph(v[:1], t[:1], proxy, graph, prior)["scores"], z[:1], atol=1e-7
        )
        with self.assertRaises(TypeError):
            predict_proxy_graph(v, t, proxy, graph, prior, labels=np.zeros(40))

    def test_prior_matches_declared_mass_and_is_shift_invariant(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=(120, 6)) * 0.02
        z[:, 3] += 0.2
        state = fit_score_prior(z, np.ones(6) / 6, 0.03)
        q = softmax(z / 0.03 + state["bias"], axis=1)
        np.testing.assert_allclose(q.mean(0), np.ones(6) / 6, atol=1e-6)
        shifted = fit_score_prior(z + np.arange(120)[:, None], np.ones(6) / 6, 0.03)
        np.testing.assert_allclose(shifted["bias"], state["bias"], atol=1e-7)
        with self.assertRaises(TypeError):
            fit_score_prior(z, np.ones(6) / 6, 0.03, labels=np.zeros(120))

    def test_proxy_uses_only_unit_features_and_soft_assignments(self):
        rng = np.random.default_rng(9)
        x = unit(rng.normal(size=(40, 8)))
        a = unit(rng.normal(size=(6, 8)))
        p = softmax(x @ a.T / 0.03, axis=1)
        state = fit_proxy(x, a, p, steps=3)
        np.testing.assert_allclose(np.linalg.norm(state["anchors"], axis=1), 1, atol=1e-5)
        self.assertTrue(np.isfinite(x @ state["anchors"].T).all())
        with self.assertRaises(ValueError):
            fit_proxy(x, a, np.ones((40, 6)), steps=3)
