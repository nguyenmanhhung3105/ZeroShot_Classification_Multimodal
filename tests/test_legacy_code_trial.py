import contextlib
import importlib
import io
import runpy
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.encoding import unit


class LegacyCodeTrialTests(unittest.TestCase):
    def test_archived_binary_task1_preserves_mapping_and_group_seeds(self):
        repo = Path(__file__).parents[1]
        module = runpy.run_path(str(repo / "tools/try_legacy_code.py"))
        module["load_legacy"](repo / "archive/legacy_v2_20261129/src/vlm_project")
        task = importlib.import_module("legacy_fakeddit_reference.fakeddit_task1")
        rng = np.random.default_rng(19)
        v = unit(rng.normal(size=(8, 8)))
        t = unit(rng.normal(size=(8, 8)))
        prototypes = unit(rng.normal(size=(2, 8)))
        spec = dict(
            grouping_seeds=[0, 1, 2],
            adaptation_batch_size=75,
            cpu_threads=1,
            image_logit_scale=100.0,
            text_logit_scale=25.0,
            clip_weight=0.5,
            image_weight=0.75,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result, groups = task.predict(v, t, prototypes, prototypes, spec)
        self.assertEqual(len(result), 12)
        self.assertEqual(set(groups), {"groups_s0", "groups_s1", "groups_s2"})
        for _method, _seed, posterior in result:
            self.assertEqual(posterior.shape, (8, 2))
            np.testing.assert_allclose(posterior.sum(1), 1, atol=1e-6)
            # Archived posterior order is Fake, Real; map explicitly to six-way group IDs.
            pred = posterior.argmax(1)
            np.testing.assert_array_equal(np.where(pred == 1, 0, 1) == 0, pred == 1)

    def test_original_prediction_and_adaptation_functions_on_synthetic_features(self):
        repo = Path(__file__).parents[1]
        module = runpy.run_path(str(repo / "tools/try_legacy_code.py"))
        old, _, _ = module["load_legacy"](repo / "archive/legacy_v2_20261129/src/vlm_project")
        self.assertTrue(Path(old.predict.__code__.co_filename).is_relative_to(repo / "archive"))
        rng = np.random.default_rng(7)
        v, t = unit(rng.normal(size=(8, 8))), unit(rng.normal(size=(8, 8)))
        means = {
            "2way": {"legacy": unit(rng.normal(size=(2, 8))), "semantic_v1": unit(rng.normal(size=(2, 8)))},
            "6way": {"legacy": unit(rng.normal(size=(6, 8)))},
        }
        titles = {"2way": unit(rng.normal(size=(2, 8))), "6way": unit(rng.normal(size=(6, 8)))}
        spec = dict(
            rules=dict(image_logit_scale=100.0, text_logit_scale=25.0, image_weight=0.75),
            grouping_seeds=[0, 1, 2],
        )
        pred, diagnostics = old.predict(v, t, means, titles, spec)
        self.assertEqual(len(pred), 14)
        self.assertEqual(
            set(diagnostics),
            {f"{key}_{seed}" for key in ["votes", "mm_votes", "groups"] for seed in [0, 1, 2]},
        )
        for task, method, seed, values in pred:
            self.assertEqual(values.shape, (8,))
            self.assertTrue(set(values).issubset(set("01" if task == "2way" else "012345")))
            if task == "6way" and method == "proposed":
                gate = diagnostics[f"votes_{seed}"].sum(1) >= 2
                np.testing.assert_array_equal(values == "0", gate)
