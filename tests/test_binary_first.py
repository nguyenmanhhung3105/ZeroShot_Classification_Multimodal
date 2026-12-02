import unittest

import numpy as np

from fakeddit_v3.binary_first import decision_logits, fit_stage, fit_threshold, group_folds, two_stage
from fakeddit_v3.block_heads import branch_contributions, fit_semantic_covariance
from fakeddit_v3.encoding import unit


class BinaryFirstTests(unittest.TestCase):
    def test_native_rule_stays_identical_and_five_class_child_is_supported(self):
        rng = np.random.default_rng(91)
        v, t = [unit(rng.normal(size=(60, 8))) for _ in range(2)]
        for count in [2, 5, 6]:
            y = np.arange(60) % count
            ai, at = [unit(rng.normal(size=(count, 8))) for _ in range(2)]
            native = fit_semantic_covariance(v, t, y, 1, ai, at)
            balanced = fit_stage(v, t, y, 1, ai, at, balance=True)
            np.testing.assert_array_equal(native["weight"], balanced["weight"])
            self.assertEqual(branch_contributions(balanced, v, t).shape, (60, 3, count))
        y = np.r_[np.zeros(12, dtype=int), np.ones(48, dtype=int)]
        model = fit_stage(v, t, y, 1, ai[:2], at[:2], balance=True)
        self.assertTrue(np.isfinite(model["weight"]).all())

    def test_threshold_uses_oof_weights_and_prediction_never_accepts_truth(self):
        margin = np.array([-2.0, -0.4, -0.2, 0.5])
        z = np.column_stack([np.zeros(4), margin])
        y = np.array([0, 0, 1, 1])
        policy = fit_threshold(z, y)
        self.assertAlmostEqual(policy["threshold"], -0.3)
        np.testing.assert_array_equal(decision_logits(z, policy["threshold"]).argmax(1), y)
        with self.assertRaises(TypeError):
            decision_logits(z, policy["threshold"], labels=y)
        groups = ["a", "a", "b", "c", "d", "e", "f", "f", "g", "h"]
        labels = np.array([0] * 5 + [1] * 5)
        folds = group_folds(labels, groups, 11)
        self.assertEqual(folds[0], folds[1])
        self.assertEqual(folds[6], folds[7])

    def test_hard_route_and_soft_joint_argmax_are_explicitly_different(self):
        root = np.log([[0.4, 0.6], [0.9, 0.1]])
        child = np.zeros((2, 5))
        out = two_stage(root, child)
        np.testing.assert_array_equal(out["hard_pred"], [1, 0])
        np.testing.assert_array_equal(out["soft_pred"], [0, 0])
        np.testing.assert_array_equal((out["hard_pred"] > 0).astype(int), out["binary_pred"])
        np.testing.assert_allclose(np.exp(out["joint_log_probabilities"]).sum(1), 1)
        with self.assertRaises(ValueError):
            two_stage(root, child[:, :4])
