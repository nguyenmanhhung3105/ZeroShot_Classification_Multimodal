import unittest
from types import SimpleNamespace

import numpy as np
import torch

from fakeddit_v3.token_features import extract_text_tokens, extract_tokens, projected_groups


class TokenFeatureTests(unittest.TestCase):
    def test_both_extraction_entry_points_reject_trainable_or_training_backbones(self):
        model = torch.nn.Linear(2, 2)
        encoder = SimpleNamespace(model=model)
        for training, trainable in [(True, False), (False, True)]:
            model.train(training).requires_grad_(trainable)
            with self.assertRaisesRegex(ValueError, "Frozen eval"):
                extract_tokens(encoder, [], [])
            with self.assertRaisesRegex(ValueError, "Frozen eval"):
                extract_text_tokens(encoder, [])

    def test_all_content_tokens_are_kept_and_special_tokens_never_pooled(self):
        image = torch.ones(2, 257, 4)
        text = torch.arange(2 * 9 * 4, dtype=torch.float32).reshape(2, 9, 4) + 1
        ids = torch.tensor([[0, 5, 6, 7, 8, 2, 1, 1, 1], [0, 9, 10, 11, 12, 13, 14, 15, 2]])
        i, t, mask, positions = projected_groups(image, text, torch.eye(4), torch.eye(4), ids, [0, 1, 2])
        self.assertEqual(i.shape, (2, 16, 4))
        self.assertEqual(t.shape, (2, 16, 4))
        self.assertEqual(mask.sum(1).tolist(), [4, 7])
        self.assertEqual([x for g in positions[0] for x in g], [1, 2, 3, 4])
        self.assertEqual([x for g in positions[1] for x in g], list(range(1, 8)))
        np.testing.assert_allclose(torch.linalg.vector_norm(i, dim=-1), 1, atol=1e-6)
        self.assertEqual(int(torch.count_nonzero(t[~mask])), 0)

    def test_image_pool_uses_spatial_cells_and_refuses_policy_changes(self):
        image = torch.zeros(1, 257, 2)
        image[:, 1:, 1] = 1
        image[:, 1:, 0] = torch.arange(256).reshape(1, 256)
        text = torch.ones(1, 4, 2)
        ids = torch.tensor([[0, 5, 6, 2]])
        i, _, _, _ = projected_groups(image, text, torch.eye(2), torch.eye(2), ids, [0, 1, 2])
        first = torch.tensor([float(np.mean([r * 16 + c for r in range(4) for c in range(4)])), 1])
        first = first / first.norm()
        torch.testing.assert_close(i[0, 0], first)
        with self.assertRaises(ValueError):
            projected_groups(image, text, torch.eye(2), torch.eye(2), ids, [0, 1, 2], grid=2)
