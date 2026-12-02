import unittest

import numpy as np
from scipy.optimize import check_grad

from fakeddit_v3.block_heads import prior_objective
from fakeddit_v3.consistency import consistency_weights, oof_predictions


class ConsistencyTests(unittest.TestCase):
    def test_weighted_gradient_positive_weights_and_class_balance(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(12, 3))
        y = np.tile(np.arange(6), 2)
        prior = rng.normal(size=(3, 6))
        theta = rng.normal(size=24) * 0.1
        w = consistency_weights(rng.normal(size=(12, 6)), y, 0.25)
        self.assertTrue(np.all(w > 0))
        for c in range(6):
            self.assertAlmostEqual(w[y == c].mean(), 1)

        def loss(p):
            return prior_objective(p, x, y, prior, 0.1, w)[0]

        def grad(p):
            return prior_objective(p, x, y, prior, 0.1, w)[1]

        self.assertLess(check_grad(loss, grad, theta), 1e-6)
        a = prior_objective(theta, x, y, prior, 0.1)
        b = prior_objective(theta, x, y, prior, 0.1, np.ones(len(y)))
        np.testing.assert_allclose(a[0], b[0], atol=1e-12)
        np.testing.assert_allclose(a[1], b[1], atol=1e-12)
        with self.assertRaises(ValueError):
            prior_objective(theta, x, y, prior, 0.1, np.zeros(len(y)))

    def test_oof_prediction_excludes_own_label_given_fixed_folds(self):
        rng = np.random.default_rng(23)
        v, t = [rng.normal(size=(24, 8)) for _ in range(2)]
        v, t = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (v, t)]
        image, title = [rng.normal(size=(2, 8)) for _ in range(2)]
        image, title = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (image, title)]
        y = np.tile([0, 1], 12)
        folds = np.repeat(np.arange(4), 6)
        z = oof_predictions(v, t, y, folds, image, title, 1)
        changed = y.copy()
        changed[0] = 1
        z2 = oof_predictions(v, t, changed, folds, image, title, 1)
        np.testing.assert_array_equal(z[folds == 0], z2[folds == 0])
