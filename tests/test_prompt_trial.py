import runpy
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.encoding import SyntheticEncoder, unit


class PromptTrialTests(unittest.TestCase):
    def test_bank_order_budget_and_scoring_controls(self):
        module = runpy.run_path(str(Path(__file__).parents[1] / "tools/try_legacy_prompts.py"))
        encode, score = module["encode_bank"], module["score_variants"]
        encoder = SyntheticEncoder()
        bank3 = {str(c): [f"Synthetic class {c} description {j}" for j in range(3)] for c in range(6)}
        bank4 = {str(c): [f"Synthetic class {c} description {j}" for j in range(4)] for c in range(6)}
        p3, p4 = encode(encoder, bank3), encode(encoder, bank4)
        self.assertEqual(p3.shape, (6, 3, 8))
        with self.assertRaises(ValueError):
            encode(encoder, {"0": ["only one class"]})
        with self.assertRaises(ValueError):
            encode(encoder, dict(reversed(list(bank3.items()))))
        v = unit(np.arange(16).reshape(2, 8) + 1)
        result = score(v, v, dict(v1_image=p3, old_image=p4, v1_title=p3, old_title=p3))
        self.assertEqual(len(result), 11)
        np.testing.assert_allclose(result["v1_raw50"], result["v1_image"], atol=1e-6)
        self.assertTrue(all(x.shape == (2, 6) and np.isfinite(x).all() for x in result.values()))
        # Image-only predictions are independent of any evaluation labels.
        np.testing.assert_allclose(result["old_image3"], np.einsum("nd,cpd->ncp", v, p4[:, :3]).mean(-1))
