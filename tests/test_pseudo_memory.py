import unittest

import numpy as np

from fakeddit_v3.encoding import unit
from fakeddit_v3.pseudo_memory import memory_density, select_diverse


class PseudoMemoryTests(unittest.TestCase):
    def test_selection_budget_and_no_label_interface(self):
        rng = np.random.default_rng(3)
        x = unit(rng.normal(size=(40, 8)))
        z = rng.normal(size=(40, 6))
        ix = select_diverse(x, z, count=5, pool=20)
        self.assertEqual(ix.shape, (6, 5))
        self.assertTrue(all(len(set(row)) == 5 for row in ix))
        with self.assertRaises(TypeError):
            select_diverse(x, z, labels=np.zeros(40))
        with self.assertRaises(ValueError):
            select_diverse(x, z, count=41, pool=41)

    def test_density_matches_explicit_mean_and_is_batch_invariant(self):
        rng = np.random.default_rng(7)
        x = unit(rng.normal(size=(10, 8))).astype(float)
        q = x[:3]
        p = np.eye(2)[np.arange(10) % 2]
        actual = memory_density(q, x, p, beta=3)
        expected = np.stack([np.log(np.exp(3 * q @ x[p[:, c] == 1].T).mean(1)) / 3 for c in range(2)], axis=1)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(memory_density(q[:1], x, p, beta=3), actual[:1])
        np.testing.assert_allclose(memory_density(q, x, p * 4, beta=3), actual)
        with self.assertRaises(ValueError):
            memory_density(q, x, np.zeros_like(p))
