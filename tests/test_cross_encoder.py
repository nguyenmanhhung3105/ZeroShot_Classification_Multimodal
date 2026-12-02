import unittest

import numpy as np

from fakeddit_v3.cross_encoder import align_images, fit_alignment, fit_score_stats, score_transform
from fakeddit_v3.encoding import unit


class CrossEncoderTests(unittest.TestCase):
    def test_rectangular_alignment_recovers_known_image_map_and_held_out_geometry(self):
        rng = np.random.default_rng(11)
        q = np.linalg.qr(rng.normal(size=(8, 5)))[0].T
        train = unit(rng.normal(size=(60, 5)))
        target = train @ q
        model = fit_alignment(train, target)
        query = unit(rng.normal(size=(12, 5)))
        np.testing.assert_allclose(align_images(model, query), query @ q, atol=1e-6)
        np.testing.assert_allclose(model["matrix"] @ model["matrix"].T, np.eye(5), atol=1e-8)
        with self.assertRaises(TypeError):
            fit_alignment(train, target, labels=np.zeros(len(train)))

    def test_query_batch_and_order_do_not_change_aligned_features(self):
        rng = np.random.default_rng(23)
        a, b = [unit(rng.normal(size=(32, d))) for d in [8, 5]]
        model = fit_alignment(a, b)
        query = unit(rng.normal(size=(8, 8)))
        together = align_images(model, query)
        separate = np.concatenate([align_images(model, q[None]) for q in query])
        np.testing.assert_allclose(together, separate, atol=1e-6)
        np.testing.assert_allclose(align_images(model, query[::-1])[::-1], together, atol=1e-6)
        with self.assertRaises(ValueError):
            align_images(model, np.zeros((4, 7)))

    def test_random_projection_is_reproducible_and_not_reported_as_learned_alignment(self):
        rng = np.random.default_rng(37)
        a = unit(rng.normal(size=(40, 6)))
        b = a.copy()
        fitted = fit_alignment(a, b)
        random = fit_alignment(a, b, random_control=True)
        np.testing.assert_array_equal(random["matrix"], fit_alignment(a, b, random_control=True)["matrix"])
        self.assertGreater(
            np.sum(align_images(fitted, a) * b, 1).mean(), np.sum(align_images(random, a) * b, 1).mean() + 0.2
        )

    def test_score_statistics_are_fitted_before_query_and_preserve_raw_identity(self):
        train = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
        stats = fit_score_stats(train)
        query = np.array([[6.0, 8.0], [1.0, 4.0]])
        np.testing.assert_array_equal(score_transform(query, stats, "raw"), query)
        np.testing.assert_allclose(score_transform(query, stats, "mean"), query - [3, 6])
        first = score_transform(query[:1], stats, "standardize")
        second = score_transform(np.r_[query[:1], [[999, -999]]], stats, "standardize")
        np.testing.assert_array_equal(first, second[:1])
        with self.assertRaises(TypeError):
            fit_score_stats(train, labels=[0, 1, 1])
        with self.assertRaises(ValueError):
            fit_score_stats([[1.0, float("nan")]])
