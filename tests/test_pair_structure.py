import unittest

import numpy as np

from fakeddit_v3.pair_structure import pair_features, rotate, subtype_scores


class PairStructureTests(unittest.TestCase):
    def test_rotation_is_orthogonal_deterministic_and_nonmutating(self):
        x = np.random.default_rng(11).normal(size=(5, 8))
        before = x.copy()
        q = rotate(np.eye(8), 433)
        np.testing.assert_allclose(q @ q.T, np.eye(8), atol=1e-12)
        np.testing.assert_allclose(rotate(x, 433), x @ q, atol=1e-12)
        np.testing.assert_array_equal(rotate(x, 433), rotate(x, 433))
        np.testing.assert_array_equal(x, before)
        with self.assertRaises(ValueError):
            rotate(np.ones((2, 3)), 433)

    def test_same_dimension_and_cross_coordinate_interaction(self):
        v = np.eye(8)[[0, 2]]
        t = np.eye(8)[[1, 3]]
        maps = ["raw", "rotated", "hybrid", "unimodal_square_control"]
        arrays = [pair_features(v, t, method, 433) for method in maps]
        self.assertEqual({a.shape for a in arrays}, {(2, 33)})
        for a in arrays:
            np.testing.assert_array_equal(a[:, :24], arrays[0][:, :24])
            np.testing.assert_array_equal(a[:, -1], arrays[0][:, -1])
        # The coordinatewise product misses e0/e1; rotated products can see it.
        self.assertEqual(float(np.abs(arrays[0][:, 24:32]).sum()), 0)
        self.assertGreater(float(np.abs(arrays[1][:, 24:32]).sum()), 0)

    def test_matched_subtypes_are_not_independent_modality_pooling(self):
        rng = np.random.default_rng(23)
        v, t = [rng.normal(size=(9, 8)) for _ in range(2)]
        v, t = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in (v, t)]
        anchors = [rng.normal(size=(6, 3, 8)) for _ in range(2)]
        anchors = [x / np.linalg.norm(x, axis=-1, keepdims=True) for x in anchors]
        matched = subtype_scores(v, t, *anchors, method="matched_subtype", task="6way")
        unpaired = subtype_scores(v, t, *anchors, method="independent_subtypes", task="6way")
        self.assertTrue(np.all(matched <= unpaired + 1e-12))
        self.assertGreater(float(np.abs(matched - unpaired).sum()), 0)
        self.assertEqual(subtype_scores(v, t, *anchors, method="matched_subtype", task="2way").shape, (9, 2))
        np.testing.assert_allclose(
            matched[:1], subtype_scores(v[:1], t[:1], *anchors, method="matched_subtype", task="6way")
        )
