import unittest

import numpy as np

from fakeddit_v3.binary import binary_metrics
from fakeddit_v3.evaluation import metrics
from tools.audit_pipeline_integrity import (
    decision_for_record,
    evaluation_mask,
    independent_metric_check,
    near_pairs,
)


class PipelineIntegrityTests(unittest.TestCase):
    def test_replay_uses_subset_population_and_rejects_wrong_count(self):
        spec = {"strict": dict(n=2, removed_dev_ids=["b"])}
        row = dict(subset="strict", n=2)
        np.testing.assert_array_equal(evaluation_mask(row, ["a", "b", "c"], spec), [True, False, True])
        with self.assertRaises(ValueError):
            evaluation_mask(dict(subset="strict", n=3), ["a", "b", "c"], spec)

    def test_hard_route_is_not_soft_argmax_and_binary_collapse(self):
        scores = {
            "root": np.array([[1.0, 0.0], [0.0, 1.0]]),
            "hard": np.array([[0.0, 3.0, 1.0, 2.0, 0.0, 0.0], [5.0, 0.0, 1.0, 2.0, 3.0, 4.0]]),
        }
        np.testing.assert_array_equal(
            decision_for_record(
                dict(key="hard", routing="hard", root_prediction="root", task="6way"), scores
            ),
            [0, 5],
        )
        np.testing.assert_array_equal(decision_for_record(dict(key="hard", task="2way"), scores), [1, 0])

    def test_hamming_screen_matches_explicit_bit_counts_across_chunk_boundary(self):
        rng = np.random.default_rng(11)
        a = rng.integers(0, 2**63, size=71, dtype=np.uint64)
        b = np.r_[a[:3], np.array([int(a[65]) ^ 3], dtype=np.uint64)]
        expected = [
            (i, j, (int(x) ^ int(y)).bit_count())
            for i, x in enumerate(a)
            for j, y in enumerate(b)
            if (int(x) ^ int(y)).bit_count() <= 4
        ]
        self.assertEqual(near_pairs(a, b), expected)

    def test_metric_reference_detects_corruption_and_handles_both_tasks(self):
        for classes, fn in [(2, binary_metrics), (6, metrics)]:
            y = np.tile(np.arange(classes), 3)
            z = np.eye(classes)[y]
            expected = fn(y, z.argmax(1))
            self.assertTrue(independent_metric_check(y, z, expected))
            expected["macro_f1"] = 0.01
            with self.assertRaises(AssertionError):
                independent_metric_check(y, z, expected)
