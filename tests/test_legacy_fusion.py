import ast
import unittest
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.encoding import unit
from fakeddit_v3.legacy_fusion import (
    adaptation_delta,
    apply_stata_delta,
    batch_stata,
    blend_anchors,
    factorial_summary,
    paired_space,
    prompt_means,
    scale_safe_stata,
    stata,
)


class LegacyFusionTests(unittest.TestCase):
    def test_supplied_unlabeled_prior_keeps_order_and_fallback(self):
        rng = np.random.default_rng(63)
        x = unit(rng.normal(size=(7, 8)))
        a = unit(rng.normal(size=(2, 8)))
        p = np.tile([0.2, 0.8], (7, 1))
        result = batch_stata(x, a, 11, batch_size=4, max_iter=1, class_prior=p)
        np.testing.assert_allclose(result["prior"], p)
        rows = result["fallback_rows"]
        np.testing.assert_allclose(result["posterior"][rows], p[rows])
        _, z = stata(x, a, max_iter=1, class_prior=p)
        np.testing.assert_allclose(z.sum(1), 1)
        with self.assertRaises(ValueError):
            stata(x, a, class_prior=p * 2)
        with self.assertRaises(ValueError):
            batch_stata(x, a, 11, class_prior=p[:3])

    def test_stata_matches_archived_formula_and_rejects_evaluation_labels(self):
        source = Path(__file__).parents[1] / "archive/legacy_v2_20261129/src/vlm_project/adaptation.py"
        tree = ast.parse(source.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "stata")
        namespace = dict(np=np, torch=torch)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        rng = np.random.default_rng(81)
        torch.set_num_threads(1)
        for classes in [2, 6]:
            x = unit(rng.normal(size=(12, 8)))
            p = unit(rng.normal(size=(classes, 8)))
            old = namespace["stata"](x, p, max_iter=2)
            current = stata(x, p, max_iter=2)
            for a, b in zip(old, current, strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(TypeError):
                stata(x, p, labels=np.zeros(12))

    def test_batch_order_group_seed_and_singleton_are_explicit(self):
        rng = np.random.default_rng(13)
        x = unit(rng.normal(size=(16, 5)))
        p = unit(rng.normal(size=(2, 5)))
        result = batch_stata(x, p, 0, batch_size=5, max_iter=1)
        order = np.random.default_rng(0).permutation(16)
        rows = order[:5]
        expected = stata(x[rows], p, max_iter=1)[1]
        np.testing.assert_array_equal(result["posterior"][rows], expected)
        self.assertEqual(result["fallback_rows"], order[-1:].tolist())
        np.testing.assert_array_equal(result["posterior"][order[-1:]], result["prior"][order[-1:]])
        other = batch_stata(x, p, 1, batch_size=5, max_iter=1)
        self.assertFalse(np.array_equal(result["groups"], other["groups"]))
        with self.assertRaises(ValueError):
            batch_stata(x, p, 0, batch_size=3)

    def test_prompt_binary_mapping_blends_and_paired_geometry(self):
        trial = dict(task="2way", labels=["0", "1"], prompts={"Fake": ["f"], "Real": ["r"]})
        mean = prompt_means(np.eye(2), {"f": 0, "r": 1}, trial)
        np.testing.assert_array_equal(mean, np.eye(2)[[1, 0]])
        trial["labels"].reverse()
        with self.assertRaises(ValueError):
            prompt_means(np.eye(2), {"f": 0, "r": 1}, trial)
        a = np.eye(2, dtype=np.float32)
        b = a[::-1]
        x, anchors = paired_space(a, b, a, b)
        np.testing.assert_allclose(x @ anchors.T, 0.75 * a @ a.T + 0.25 * b @ b.T, atol=1e-7)
        np.testing.assert_allclose(blend_anchors(a, b, 0.5), unit(0.5 * a + 0.5 * b))

    def test_correction_preserves_base_and_can_be_replayed_without_labels(self):
        z = np.array([[1.0, 2.0], [3.0, 0.0]])
        prior = np.array([[0.2, 0.8], [0.9, 0.1]])
        after = np.array([[0.3, 0.7], [0.8, 0.2]])
        np.testing.assert_array_equal(apply_stata_delta(z, prior, after, 0), z)
        delta = adaptation_delta(prior, after)
        np.testing.assert_allclose(apply_stata_delta(z, prior, after), z + 0.25 * delta)
        np.testing.assert_array_equal(apply_stata_delta(z, prior, prior), z)
        with self.assertRaises(ValueError):
            adaptation_delta(prior, after * 2)

    def test_factorial_seed_aggregation_does_not_select_best_seed(self):
        records = []
        for seed in [11, 23]:
            for prompt in [0, 1]:
                for group in [0, 1, 2]:
                    value = seed / 100 + prompt / 10 + group / 100
                    records.append(
                        dict(
                            task="2way",
                            phase="few",
                            method="m",
                            family="waffle",
                            modality="image_title",
                            seed=seed,
                            prompt_seed=prompt,
                            grouping_seed=group,
                            metrics=dict(
                                macro_f1=value, accuracy=value, balanced_accuracy=value, recall=[value] * 2
                            ),
                        )
                    )
        summary = factorial_summary(records)[0]
        self.assertEqual(summary["cells"], 12)
        self.assertAlmostEqual(summary["macro_f1_mean"], 0.23)
        self.assertEqual(len(summary["seed_marginal_macro_f1"]), 2)
        self.assertEqual(len(summary["grouping_seed_marginal_macro_f1"]), 3)

    def test_scale_safe_correction_is_bounded_and_full_intervention_recomputes_stata(self):
        rng = np.random.default_rng(123)
        x = unit(rng.normal(size=(8, 4)))
        anchors = unit(rng.normal(size=(2, 4)))

        def predict(features):
            base = features @ anchors.T
            batch = batch_stata(features, anchors, 0, batch_size=8, max_iter=1)
            return scale_safe_stata(base, batch["prior"], batch["posterior"])

        before = predict(x)
        changed = x.copy()
        changed[0] = -changed[0]
        after = predict(changed)
        target = before["logits"][0].argmax()
        self.assertTrue(np.isfinite(after["logits"][0, target] - before["logits"][0, target]))
        z = np.asarray(x @ anchors.T, dtype=float)
        bound = 0.25 * np.linalg.norm(z - z.mean(1, keepdims=True), axis=1)
        self.assertTrue(np.all(np.linalg.norm(before["adjustment"], axis=1) <= bound + 1e-12))
        np.testing.assert_array_equal(before["logits"], z + before["adjustment"])
        np.testing.assert_array_equal(before["logits"].argmax(1), z.argmax(1))
        prior = np.full((8, 2), 0.5)
        posterior = np.tile([0.99, 0.01], (8, 1))
        zero = scale_safe_stata(np.ones((8, 2)), prior, posterior)
        np.testing.assert_array_equal(zero["adjustment"], 0)
