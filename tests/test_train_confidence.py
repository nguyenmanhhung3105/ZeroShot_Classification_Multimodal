import unittest

import numpy as np
from scipy.special import softmax
from sklearn.metrics import log_loss

from tools.calibrate_train_selected import confidence, risk


class TrainConfidenceTests(unittest.TestCase):
    def test_binary_and_six_way_nll_match_independent_reference(self):
        for n in [2, 6]:
            z = np.random.default_rng(n).normal(size=(30, n))
            y = np.arange(30) % n
            for t in [0.5, 1, 2]:
                r = confidence(z, y, t)
                self.assertAlmostEqual(r["nll"], log_loss(y, softmax(z / t, axis=1)))
                self.assertEqual(sum(b["count"] for b in r["bins"]), 30)
                np.testing.assert_array_equal(z.argmax(1), softmax(z / t, axis=1).argmax(1))

    def test_rejects_invalid_labels_and_nonfinite_logits(self):
        with self.assertRaises(ValueError):
            confidence(np.zeros((2, 2)), np.array([0, 2]))
        with self.assertRaises(ValueError):
            confidence(np.array([[np.nan, 0]]), np.array([0]))
        with self.assertRaises(ValueError):
            confidence(np.zeros((1, 2)), np.array([0]), 0)

    def test_review_abstention_counts_misses_in_class_recall(self):
        z = np.array([[4.0, 0], [0, 0], [0, 4.0]])
        r = risk(z, np.array([0, 1, 1]), 1, 0.9)
        self.assertEqual(r["count"], 2)
        self.assertEqual(r["risk"], 0)
        self.assertEqual(r["recall_with_abstention"], [1.0, 0.5])
