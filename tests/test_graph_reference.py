import unittest

import numpy as np

from fakeddit_v3.graph_reference import fit_graph, pack_graph, predict_graph, restore_graph


class GraphReferenceTests(unittest.TestCase):
    def test_separate_affinity_channel_preserves_original_and_thin_cache_is_checked(self):
        x = np.repeat(np.eye(2), 3, axis=0)
        a = np.eye(2)
        original = fit_graph(x, a, k=2)
        explicit = fit_graph(x, a, k=2, class_affinities=x @ a.T)
        np.testing.assert_array_equal(original["values"], explicit["values"])
        expected = predict_graph(original, a)
        np.testing.assert_array_equal(predict_graph(explicit, a, class_affinities=a @ a.T), expected)
        with self.assertRaises(ValueError):
            predict_graph(explicit, a)
        packed = pack_graph(explicit)
        self.assertNotIn("train", packed)
        restored = restore_graph(packed, x)
        np.testing.assert_array_equal(predict_graph(restored, a, class_affinities=a @ a.T), expected)
        with self.assertRaises(ValueError):
            restore_graph(packed, x[::-1])

    def test_sparse_fixed_point_matches_independent_dense_solution(self):
        x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        a = np.eye(2)
        model = fit_graph(x, a, k=1)
        w = np.zeros((6, 6))
        for i, j, value in [(2, 3, 2), (4, 5, 2), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)]:
            w[i, j] = w[j, i] = value
        inverse = 1 / np.sqrt(w.sum(1))
        s = inverse[:, None] * w * inverse[None, :]
        y = np.zeros((6, 2))
        y[:2] = np.eye(2)
        expected = np.linalg.solve(np.eye(6) - 0.3 * s, y)
        np.testing.assert_allclose(model["values"], expected, atol=1e-9)
        self.assertLess(float(model["residual"]), 1e-9)
        np.testing.assert_array_equal(predict_graph(model, a).argmax(1), [0, 1])

    def test_query_is_inductive_and_labels_are_not_accepted(self):
        x = np.repeat(np.eye(2), 3, axis=0)
        model = fit_graph(x, np.eye(2), k=2)
        first = predict_graph(model, np.eye(2))
        second = predict_graph(model, np.array([[1.0, 0.0], [2**-0.5, 2**-0.5], [0.0, 1.0]]))
        np.testing.assert_array_equal(first, second[[0, 2]])
        with self.assertRaises(TypeError):
            fit_graph(x, np.eye(2), labels=np.zeros(6))
        with self.assertRaises(ValueError):
            predict_graph(model, np.zeros((2, 3)))

    def test_graph_rejects_nonfinite_and_nonunit_inputs(self):
        with self.assertRaises(ValueError):
            fit_graph([[1.0, float("nan")], [0.0, 1.0]], np.eye(2))
        with self.assertRaises(ValueError):
            fit_graph([[3.0, 0.0], [0.0, 3.0]], np.eye(2))
