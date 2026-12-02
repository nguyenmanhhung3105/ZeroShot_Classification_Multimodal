import unittest

import numpy as np

from fakeddit_v3.ambiguity import PAIRS, ambiguity_report, fit_specialists, pair_class_scores, refine_scores
from fakeddit_v3.encoding import unit


class AmbiguityTests(unittest.TestCase):
    def test_specialist_oof_excludes_own_label(self):
        rng = np.random.default_rng(23)
        v, t = [unit(rng.normal(size=(48, 8))) for _ in range(2)]
        y = np.repeat(np.arange(6), 8)
        folds = np.arange(48) % 4
        _, first = fit_specialists(v, t, y, folds, 1)
        changed = y.copy()
        changed[0] = 1
        _, second = fit_specialists(v, t, changed, folds, 1)
        np.testing.assert_allclose(first["base"][0], second["base"][0])
        np.testing.assert_allclose(first["pair"][0], second["pair"][0])

    def test_pair_orientation_top2_and_identity(self):
        base = np.array([[3.0, 2.0, 0.0, -1.0, -2.0, -3.0]])
        pair = np.zeros((1, 15))
        pair[0, PAIRS.index((0, 1))] = 4
        model = dict(
            temperature=np.ones(15),
            median_oof_margin=np.array(0.5),
            scale_wins=np.array(1),
            scale_logodds=np.array(1),
        )
        np.testing.assert_allclose(refine_scores(base, pair, model, mode="top2", weight=0), base)
        np.testing.assert_allclose(
            refine_scores(base, pair, model, mode="top2", weight=1, gate="median"), base
        )
        changed = refine_scores(base, pair, model, mode="top2", weight=1)
        self.assertEqual(changed.argmax(1)[0], 1)
        np.testing.assert_allclose(changed[:, 2:], base[:, 2:])
        wins = pair_class_scores(pair, "wins")
        self.assertGreater(wins[0, 1], wins[0, 0])
        np.testing.assert_allclose(wins.sum(1), 0)

    def test_uncertainty_report_does_not_call_confidence_truth(self):
        logits = np.array(
            [
                [10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.99, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            ]
        )
        labels = np.array([1, 1, 2, 3])
        report = ambiguity_report(logits, labels)
        self.assertEqual(report["errors"], 2)
        self.assertEqual(report["wrong_with_gold_in_top2"], 2)
        self.assertEqual(report["wrong_with_gold_below_top2"], 0)
        self.assertEqual(report["gold_rank_counts"], [2, 2, 0, 0, 0, 0])
        self.assertTrue(report["top2_accuracy"] == 1)
        self.assertEqual(sum(b["count"] for b in report["margin_bins"]), 4)
        with self.assertRaises(ValueError):
            refine_scores(logits, np.zeros((4, 14)), dict(temperature=np.ones(14)), mode="top2", weight=0.5)
