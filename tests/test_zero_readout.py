import unittest

import numpy as np

from fakeddit_v3.binary import group_anchors
from fakeddit_v3.encoding import unit
from tools.check_zero_readout import branch, eligible_main


class ZeroReadoutTests(unittest.TestCase):
    def test_native_readout_matches_existing_grouped_anchors(self):
        rng = np.random.default_rng(5)
        p = unit(rng.normal(size=(18, 8))).reshape(6, 3, 8)
        q = unit(rng.normal(size=(10, 8)))
        np.testing.assert_allclose(branch(q, p, "6way", "unit_mean"), q @ unit(p.mean(1)).T)
        np.testing.assert_allclose(branch(q, p, "2way", "unit_mean"), q @ group_anchors(unit(p.mean(1))).T)

    def test_logmeanexp_does_not_reward_duplicate_descriptors(self):
        rng = np.random.default_rng(4)
        p = unit(rng.normal(size=(6, 8)))[:, None, :]
        q = unit(rng.normal(size=(10, 8)))
        # All five fake classes use the same descriptor, so15 copies must not add log-count bias.
        p[1:] = p[1]
        r = branch(q, p, "2way", "logmeanexp30")
        np.testing.assert_allclose(r[:, 0], q @ p[0, 0], atol=1e-7)
        np.testing.assert_allclose(r[:, 1], q @ p[1, 0], atol=1e-7)

    def test_controls_and_single_modality_cannot_be_main(self):
        self.assertFalse(eligible_main("main/unit_mean/raw/w1"))
        self.assertFalse(eligible_main("main/unit_mean/raw/w0"))
        self.assertFalse(eligible_main("main/geometry/permuted_classes_control/r0.25"))
        self.assertTrue(eligible_main("main/unit_mean/raw/w0.75"))
        self.assertTrue(eligible_main("main/geometry/class_conditioned/r0.1"))
        self.assertFalse(eligible_main("main/unit_mean/row_std/w0.75", "2way"))
        self.assertTrue(eligible_main("main/unit_mean/row_std/w0.75", "6way"))
