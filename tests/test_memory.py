import unittest

import numpy as np

from fakeddit_v3.memory import SupportMemory


class MemoryTests(unittest.TestCase):
    def test_balancing_residual_replay_and_batch_independence(self):
        support = np.eye(6, dtype=np.float32)
        memory = SupportMemory(support, support, np.arange(6), list("abcdef"))
        scores = memory.scores(support, support)
        np.testing.assert_array_equal(scores.argmax(1), np.arange(6))
        np.testing.assert_allclose(np.exp(scores).sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(scores[:1], memory.scores(support[:1], support[:1]), atol=1e-6)
        base = np.arange(36).reshape(6, 6).astype(float)
        np.testing.assert_array_equal(memory.predict(support, support, base_logits=base, weight=0), base)
        # Duplicating one class must not introduce a class-count prior.
        expanded = SupportMemory(
            np.r_[support, support[:1]], np.r_[support, support[:1]], np.r_[np.arange(6), 0], list("abcdefg")
        )
        np.testing.assert_allclose(expanded.scores(support, support), scores, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "overlap"):
            memory.scores(support, support, query_ids=list("abcdef"))
        for beta in [0, np.nan]:
            with self.assertRaises(ValueError):
                memory.scores(support, support, beta=beta)

    def test_image_control_ignores_title_while_vt_uses_it(self):
        v = np.eye(6, dtype=np.float32)
        memory = SupportMemory(v, v, np.arange(6), list("abcdef"))
        np.testing.assert_array_equal(
            memory.scores(v, v, modality="image"), memory.scores(v, v[::-1], modality="image")
        )
        self.assertFalse(np.allclose(memory.scores(v, v), memory.scores(v, v[::-1])))
