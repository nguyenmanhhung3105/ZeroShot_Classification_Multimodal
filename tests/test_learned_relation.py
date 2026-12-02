import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fakeddit_v3.encoding import unit
from fakeddit_v3.learned_relation import (
    RelationResidual,
    fit_residual,
    predict_combined,
    residual_state,
    restore_residual,
)
from fakeddit_v3.relations import fit_relation_geometry, relation_geometry
from tools.try_relation_learning import grouped_folds


class LearnedRelationTests(unittest.TestCase):
    def test_matched_parameter_control_has_no_new_cross_modal_interaction(self):
        rng = np.random.default_rng(11)
        v, t = [unit(rng.normal(size=(8, 6))) for _ in range(2)]
        counts = []
        for kind in ["bilinear", "additive_square"]:
            torch.manual_seed(11)
            model = RelationResidual(6, 6, 3, kind)
            model.fit_scaling(torch.tensor(v), torch.tensor(t))
            with torch.no_grad():
                model.output.weight.normal_()
            p = np.roll(np.arange(8), 1)
            cross = (
                model.predict(v, t)
                - model.predict(v, t[p])
                - model.predict(v[p], t)
                + model.predict(v[p], t[p])
            )
            if kind == "bilinear":
                self.assertGreater(np.max(np.abs(cross)), 0.01)
            else:
                np.testing.assert_allclose(cross, 0, atol=2e-6)
            counts.append(sum(p.numel() for p in model.parameters()))
        self.assertEqual(counts[0], counts[1])

    def test_residual_replay_and_full_branch_contributions_preserve_predictions(self):
        rng = np.random.default_rng(23)
        v, t = [unit(rng.normal(size=(12, 6))) for _ in range(2)]
        y = np.tile(np.arange(6), 2)
        teacher = rng.normal(size=(12, 6))
        model = fit_residual(v, t, y, teacher, 11, kind="bilinear", regularization=1.0, rank=3, epochs=4)
        base = dict(weight=rng.normal(size=(6, 25)), bias=rng.normal(size=6), classes=np.arange(6))
        predicted = predict_combined(base, model, v, t)
        np.testing.assert_allclose(predicted["contributions"].sum(1), predicted["logits"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.npz"
            np.savez_compressed(path, **residual_state(model))
            with np.load(path, allow_pickle=False) as state:
                loaded = restore_residual(dict(dim=6, classes=6, rank=3, kind="bilinear"), state)
            np.testing.assert_array_equal(loaded.predict(v, t), model.predict(v, t))
        batch = np.concatenate([model.predict(v[i : i + 1], t[i : i + 1]) for i in range(len(v))])
        np.testing.assert_allclose(batch, model.predict(v, t), atol=2e-6)
        with self.assertRaises(TypeError):
            model.predict(v, t, labels=y)

    def test_zero_output_initialization_keeps_existing_base_unchanged(self):
        rng = np.random.default_rng(37)
        v, t = [unit(rng.normal(size=(8, 6))) for _ in range(2)]
        model = RelationResidual(6, 2, 3, "bilinear")
        np.testing.assert_array_equal(model.predict(v, t), np.zeros((8, 2)))

    def test_relation_geometry_is_train_only_and_group_folds_do_not_split_groups(self):
        rng = np.random.default_rng(53)
        v, t = [unit(rng.normal(size=(12, 6))) for _ in range(2)]
        stats = fit_relation_geometry(v[:8], t[:8])
        first = relation_geometry(v[8:], t[8:], stats)
        np.testing.assert_allclose(first[0], relation_geometry(v[8:9], t[8:9], stats)[0])
        groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
        labels = np.repeat([0, 0, 1, 1], 2)
        folds = grouped_folds(labels, groups, 11, 2)
        for g in set(groups):
            self.assertEqual(len(set(folds[np.array(groups) == g])), 1)
        with self.assertRaises(TypeError):
            fit_relation_geometry(v, t, labels=np.zeros(12))
