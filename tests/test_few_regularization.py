import unittest

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.binary_first import fit_stage
from fakeddit_v3.encoding import unit
from fakeddit_v3.head_trials import predict_affine


class FewRegularizationTests(unittest.TestCase):
    def test_signed_coordinate_permutation_is_only_a_reparameterization(self):
        rng = np.random.default_rng(72)
        v, t = [unit(rng.normal(size=(48, 8))) for _ in range(2)]
        image, title = [unit(rng.normal(size=(6, 8))) for _ in range(2)]
        y = np.arange(48) % 6
        order = rng.permutation(8)
        signs = rng.choice([-1.0, 1.0], size=8)
        model = fit_stage(v, t, y, 1, image, title)
        vp, tp = v[:, order] * signs, t[:, order] * signs
        rotated = fit_stage(vp, tp, y, 1, image[:, order] * signs, title[:, order] * signs)
        a = predict_affine(model, probe_features(v, t, "vtr_raw"))
        b = predict_affine(rotated, probe_features(vp, tp, "vtr_raw"))
        np.testing.assert_allclose(a, b, atol=1e-4)
        np.testing.assert_array_equal(a.argmax(1), b.argmax(1))

    def test_regularization_guards_and_support_prior_shape(self):
        rng = np.random.default_rng(2)
        v, t = [unit(rng.normal(size=(24, 8))) for _ in range(2)]
        image, title = [unit(rng.normal(size=(6, 8))) for _ in range(2)]
        y = np.arange(24) % 6
        model = fit_stage(v, t, y, 1, image, title, support_prior_mix=0.5, relation_multiplier=2)
        self.assertEqual(model["weight"].shape, (6, 33))
        self.assertTrue(np.isfinite(model["weight"]).all())
        for kw in [
            dict(relation_multiplier=0),
            dict(support_prior_mix=1.1),
            dict(covariance_shrinkage=0),
            dict(covariance_weight=2),
        ]:
            with self.assertRaises(ValueError):
                fit_stage(v, t, y, 1, image, title, **kw)
