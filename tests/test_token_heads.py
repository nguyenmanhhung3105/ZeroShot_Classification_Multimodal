import unittest

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.block_heads import fit_semantic_covariance
from fakeddit_v3.encoding import unit
from fakeddit_v3.head_trials import predict_affine
from fakeddit_v3.token_heads import (
    fit_token_head,
    local_summary,
    local_zero_scores,
    token_contributions,
    token_design,
)


class TokenHeadTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.v, self.t = [unit(rng.normal(size=(36, 8))) for _ in range(2)]
        self.i, self.w = [rng.normal(size=(36, 16, 8)) for _ in range(2)]
        self.mask = np.ones((36, 16), dtype=bool)
        self.mask[:, 6:] = False
        self.a, self.b = [unit(rng.normal(size=(6, 8))) for _ in range(2)]

    def test_global_head_matches_existing_two_and_six_way_rule(self):
        x = probe_features(self.v, self.t, "vtr_raw")
        for count in [2, 6]:
            y = np.arange(36) % count
            a, b = self.a[:count], self.b[:count]
            old = fit_semantic_covariance(self.v, self.t, y, 1, a, b)
            new = fit_token_head(x, y, 8, 1, a, b)
            np.testing.assert_allclose(predict_affine(old, x), predict_affine(new, x), atol=1e-7)

    def test_masked_padding_has_no_effect_and_all_scorers_are_inductive(self):
        methods = [
            "native",
            "patch_mean",
            "word_mean",
            "both_mean",
            "matched_mean",
            "patch_max",
            "joint_local",
            "scrambled_correspondence_control",
        ]
        for method in methods:

            def score(i, w, m, v, t, method=method):
                return local_zero_scores(
                    v,
                    t,
                    i,
                    w,
                    m,
                    self.a,
                    self.b,
                    method=method,
                    local_image_anchors=self.a,
                    local_title_anchors=self.b,
                )

            before = score(self.i.copy(), self.w.copy(), self.mask, self.v, self.t)
            changed = self.w.copy()
            changed[~self.mask] *= 100
            after = score(self.i.copy(), changed, self.mask, self.v, self.t)
            np.testing.assert_allclose(before, after, atol=1e-12)
            one = score(self.i[:1].copy(), self.w[:1].copy(), self.mask[:1], self.v[:1], self.t[:1])
            np.testing.assert_allclose(before[:1], one, atol=1e-12)
            if method == "native":
                np.testing.assert_allclose(
                    before, 0.75 * self.v @ self.a.T + 0.25 * self.t @ self.b.T, atol=1e-7
                )

    def test_feature_control_width_and_exact_branch_sum_and_label_free_prediction(self):
        summary = local_summary(self.i, self.w, self.mask)
        pair = token_design(self.v, self.t, summary, "local_pair")
        control = token_design(self.v, self.t, summary, "unimodal_control")
        self.assertEqual(pair.shape, control.shape)
        self.assertEqual(pair.shape[1], 6 * 8 + 1 + 256)
        y = np.arange(36) % 6
        model = fit_token_head(pair, y, 8, 1, self.a, self.b)
        z = predict_affine(model, pair)
        np.testing.assert_allclose(token_contributions(model, pair, 8).sum(1), z, atol=1e-8)
        y[:] = 0
        np.testing.assert_array_equal(predict_affine(model, pair), z)
