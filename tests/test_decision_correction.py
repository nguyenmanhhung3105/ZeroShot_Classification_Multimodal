import unittest

import numpy as np

from fakeddit_v3.decision_correction import fit_correction, fold_correction, predict_correction
from fakeddit_v3.head_trials import predict_affine


class DecisionCorrectionTests(unittest.TestCase):
    def test_fold_and_common_shift_invariance(self):
        rng = np.random.default_rng(5)
        for count in [2, 6]:
            x = rng.normal(size=(60, 10))
            base = dict(
                weight=rng.normal(size=(count, 10)), bias=rng.normal(size=count), classes=np.arange(count)
            )
            z = predict_affine(base, x)
            y = np.arange(60) % count
            for kind in ["identity", "temperature", "bias", "diagonal", "full"]:
                correction = fit_correction(z, y, kind)
                expected = predict_correction(correction, z)
                np.testing.assert_allclose(
                    predict_affine(fold_correction(base, correction), x), expected, atol=1e-9
                )
                np.testing.assert_allclose(
                    predict_correction(correction, z + np.arange(60)[:, None]), expected, atol=1e-9
                )
                if kind in ["identity", "temperature"]:
                    np.testing.assert_array_equal(expected.argmax(1), z.argmax(1))
        with self.assertRaises(TypeError):
            predict_correction(correction, z, labels=y)

    def test_invalid_oof_labels_rejected(self):
        with self.assertRaises(ValueError):
            fit_correction(np.ones((10, 6)), np.zeros(10, dtype=int), "full")


class KernelCorrectionTests(unittest.TestCase):
    def test_serialized_kernel_map_and_shift_invariance(self):
        from fakeddit_v3.decision_correction import fit_kernel_correction, predict_kernel_correction

        rng = np.random.default_rng(91)
        z = rng.normal(size=(48, 6))
        y = np.arange(48) % 6
        model = fit_kernel_correction(z, y, 1, 0.1)
        a = predict_kernel_correction(model, z)
        np.testing.assert_allclose(predict_kernel_correction(model, z + np.arange(48)[:, None]), a, atol=1e-8)
        self.assertEqual(a.shape, (48, 6))
        with self.assertRaises(TypeError):
            predict_kernel_correction(model, z, labels=y)
