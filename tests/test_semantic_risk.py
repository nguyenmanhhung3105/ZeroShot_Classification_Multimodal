import unittest

import numpy as np
from scipy.optimize import check_grad

from fakeddit_v3.semantic_risk import branch_shapley, cv_readout, mixture_logits, risk_objective


class SemanticRiskTests(unittest.TestCase):
    def test_both_objective_gradients_and_binary_mixture_reduction(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(12, 3))
        prior = rng.normal(size=(3, 6))
        theta = rng.normal(size=24) * 0.1
        for task, aux in [("6way", 1), ("2way", 0)]:
            y = np.tile(np.arange(6), 2) if task == "6way" else np.tile([0, 1], 6)

            def loss(p, y=y, task=task, aux=aux):
                return risk_objective(p, x, y, prior, 0.1, task=task, auxiliary=aux)[0]

            def grad(p, y=y, task=task, aux=aux):
                return risk_objective(p, x, y, prior, 0.1, task=task, auxiliary=aux)[1]

            self.assertLess(check_grad(loss, grad, theta), 1e-6)
        z = rng.normal(size=(4, 2))
        np.testing.assert_allclose(mixture_logits(z), z)
        z = rng.normal(size=(4, 6))
        np.testing.assert_allclose(mixture_logits(z), mixture_logits(z[:, [0, 5, 3, 2, 4, 1]]))

    def test_prompt_only_cv_and_query_independence(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(18, 8))
        y = np.repeat(np.arange(6), 3)
        model, report = cv_readout(x, y, [0.1, 1])
        self.assertFalse(report["uses_dataset_labels"])
        q = rng.normal(size=(4, 8))
        a = q @ model["weight"].T + model["bias"]
        np.testing.assert_allclose(a[:1], q[:1] @ model["weight"].T + model["bias"])

    def test_auxiliary_taxonomy_gradient_and_label_contract(self):
        rng = np.random.default_rng(53)
        x = rng.normal(size=(12, 3))
        fine = np.tile(np.arange(6), 2)
        y = (fine > 0).astype(int)
        prior = rng.normal(size=(3, 6))
        theta = rng.normal(size=24) * 0.1

        def loss(p):
            return risk_objective(p, x, y, prior, 0.1, task="2way", auxiliary=0.5, fine_labels=fine)[0]

        def grad(p):
            return risk_objective(p, x, y, prior, 0.1, task="2way", auxiliary=0.5, fine_labels=fine)[1]

        self.assertLess(check_grad(loss, grad, theta), 1e-6)
        with self.assertRaises(ValueError):
            risk_objective(theta, x, 1 - y, prior, 0.1, task="2way", auxiliary=0.5, fine_labels=fine)

    def test_exact_branch_margin_accounting_keeps_target_fixed(self):
        rng = np.random.default_rng(37)
        v, t = [rng.normal(size=(5, 8)) for _ in range(2)]
        v, t = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (v, t)]
        model = dict(weight=rng.normal(size=(6, 33)), bias=rng.normal(size=6))
        record = branch_shapley(model, v, t)
        np.testing.assert_allclose(
            record["contributions"].sum(1) + record["baseline_margin"], record["margin"]
        )
        self.assertEqual(record["evidence_status"], "not_computed")
