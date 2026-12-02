import ast
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.adaptation import probe_features
from fakeddit_v3.encoding import unit
from fakeddit_v3.zeroshot import predict, probability_fusion


class LegacyAdjustmentTests(unittest.TestCase):
    def test_probability_blend_matches_archived_fuse_and_is_shift_invariant(self):
        path = Path(__file__).parents[1] / "archive/legacy_v2_20261129/src/vlm_project/methods.py"
        functions = [
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name in {"probabilities", "fuse"}
        ]
        namespace = {"np": np}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
        rng = np.random.default_rng(11)
        a, b = rng.normal(size=(8, 6)), rng.normal(size=(8, 6))
        result = probability_fusion(a, b)
        np.testing.assert_allclose(
            result["scores"],
            namespace["fuse"](result["image_probabilities"], result["title_probabilities"], 0.75),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            result["scores"], probability_fusion(a + 100, b - 200)["scores"], atol=1e-12
        )
        np.testing.assert_allclose(result["scores"].sum(1), 1)
        with self.assertRaises(ValueError):
            probability_fusion(a, b, image_scale=0)

    def test_integrated_weighted_method_matches_fusion_and_branch_contributions(self):
        rng = np.random.default_rng(71)
        v, t = unit(rng.normal(size=(12, 8))), unit(rng.normal(size=(12, 8)))
        p = {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
        out = predict(v, t, p, "weighted_vt_prob")
        expected = probability_fusion(
            v @ unit(p["image"].mean(1)).T, t @ unit(p["title"].mean(1)).T, image_scale=10, title_scale=10
        )["scores"]
        np.testing.assert_allclose(out["scores"], expected)
        np.testing.assert_allclose(out["contributions"].sum(1), expected)
        np.testing.assert_array_equal(out["alpha"][:, 2], 0)
        raw = predict(v, t, p, "weighted_vt")
        np.testing.assert_allclose(
            raw["scores"],
            0.75 * (v @ unit(p["image"].mean(1)).T) + 0.25 * (t @ unit(p["title"].mean(1)).T),
            atol=1e-6,
        )

    def test_pair_normalization_keeps_relation_cosine_before_scaling(self):
        rng = np.random.default_rng(37)
        v, t = unit(rng.normal(size=(12, 4))), unit(rng.normal(size=(12, 4)))
        np.testing.assert_allclose(np.linalg.norm(probe_features(v, t, "vt_unit"), axis=1), 1, atol=1e-6)
        raw = probe_features(v, t, "vtr_raw")
        np.testing.assert_allclose(raw[:, -1], (v * t).sum(1), atol=1e-6)
        scaled = probe_features(v, t, "vtr_unit")
        np.testing.assert_allclose(np.linalg.norm(scaled, axis=1), 1, atol=1e-6)

    def test_probe_stays_six_way_and_balancing_is_noop_for_equal_support(self):
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError:
            self.skipTest("Optional research extra not installed")
        x = np.tile(np.eye(6), (3, 1))
        y = np.tile(np.arange(6), 3)
        plain = LogisticRegression(solver="lbfgs", tol=1e-6, max_iter=2000).fit(x, y)
        balanced = LogisticRegression(solver="lbfgs", class_weight="balanced", tol=1e-6, max_iter=2000).fit(
            x, y
        )
        np.testing.assert_array_equal(balanced.classes_, np.arange(6))
        np.testing.assert_allclose(plain.decision_function(x), balanced.decision_function(x), atol=1e-12)
