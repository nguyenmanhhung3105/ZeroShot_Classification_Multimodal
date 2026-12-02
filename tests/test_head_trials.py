import tempfile
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.head_trials import (
    anchor_features,
    class_anchors,
    crossfit_anchor_features,
    fit_affine,
    fit_hierarchy,
    fit_margin,
    fit_rbf,
    hierarchical_scores,
    log_softmax,
    predict_affine,
    predict_hierarchy,
    predict_margin,
    predict_rbf,
)


class HeadTrialTests(unittest.TestCase):
    def test_anchor_crossfit_excludes_own_label_and_preserves_pair_interaction(self):
        rng = np.random.default_rng(11)
        v, t = [rng.normal(size=(24, 8)) for _ in range(2)]
        v, t = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in [v, t]]
        y, folds = np.repeat(np.arange(6), 4), np.arange(24) % 4
        original = crossfit_anchor_features(v, t, y, folds)
        changed = y.copy()
        changed[0] = 1
        np.testing.assert_allclose(original[0], crossfit_anchor_features(v, t, changed, folds)[0])
        anchors = class_anchors(v, t, y)
        a = anchor_features(v, t, anchors)
        np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1)
        self.assertEqual(a.shape, (24, 54))

    def test_margin_export_replays_each_kernel(self):
        x, y = np.tile(np.eye(6), (3, 1)), np.tile(np.arange(6), 3)
        for kind in ["linear", "poly", "rbf"]:
            model = fit_margin(x, y, 10, kind)
            scores = predict_margin(model, x[:6])
            np.testing.assert_array_equal(scores.argmax(1), np.arange(6))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "head.npz"
                np.savez_compressed(path, **model)
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_allclose(scores, predict_margin(saved, x[:6]))

    def test_factorization_identity_and_extreme_probabilities(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=(12, 6))
        fake_lse = np.logaddexp.reduce(z[:, 1:], axis=1)
        np.testing.assert_allclose(hierarchical_scores(fake_lse - z[:, 0], z[:, 1:]), log_softmax(z))
        scores = hierarchical_scores(np.array([-1e4, 1e4]), np.zeros((2, 5)))
        np.testing.assert_allclose(np.exp(scores).sum(1), 1)
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(ValueError):
            hierarchical_scores(np.array([0]), np.zeros((1, 6)))

    def test_replay_and_label_free_predict(self):
        x = np.tile(np.eye(6), (3, 1))
        y = np.tile(np.arange(6), 3)
        models = [
            (fit_affine(x, y, 10), predict_affine),
            (fit_hierarchy(x, y, 10), predict_hierarchy),
            (fit_rbf(x, y, 2, 0.01), predict_rbf),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for i, (model, predict) in enumerate(models):
                z = predict(model, x[:6])
                np.testing.assert_array_equal(z.argmax(1), np.arange(6))
                p = Path(folder) / f"{i}.npz"
                np.savez_compressed(p, **model)
                with np.load(p, allow_pickle=False) as saved:
                    np.testing.assert_allclose(z, predict(saved, x[:6]))
            with self.assertRaises(ValueError):
                fit_hierarchy(x[y != 0], y[y != 0], 10)
            with self.assertRaises(ValueError):
                predict_rbf(models[-1][0], np.zeros((1, 6)))

    def test_train_only_fit_and_evaluation_labels_have_no_inference_path(self):
        x, y = np.tile(np.eye(6), (3, 1)), np.tile(np.arange(6), 3)
        model = fit_hierarchy(x, y, 10, binary_balance=True)
        a = predict_hierarchy(model, x)
        evaluation_labels = np.arange(len(x)) % 6
        evaluation_labels[:] = 5 - evaluation_labels
        np.testing.assert_array_equal(a, predict_hierarchy(model, x))
        np.testing.assert_allclose(np.exp(a).sum(1), 1)
