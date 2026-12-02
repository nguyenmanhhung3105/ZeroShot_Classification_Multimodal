import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fakeddit_v3.binary import (
    binary_labels,
    binary_metrics,
    fit_binary,
    group_anchors,
    predict_binary,
    select_binary_support,
)
from fakeddit_v3.common import read_json, verify_files, write_json
from tools.run_two_tasks import execute


class DirectBinaryTests(unittest.TestCase):
    def test_prepare_only_does_not_access_cohort_cache_or_models(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = read_json("configs/fakeddit_v3/two_tasks_v1.json")
            write_json(root / "config.json", config)
            with patch("tools.run_two_tasks.feature_block", side_effect=AssertionError("Data accessed")):
                execute(root / "config.json", root / "prepared", root / "results")
            verify_files(root / "prepared")
            self.assertFalse((root / "results").exists())
            with self.assertRaises(FileExistsError):
                execute(root / "config.json", root / "prepared", root / "results")
            config["test_enabled"] = True
            write_json(root / "forbidden.json", config)
            with self.assertRaises(ValueError):
                execute(root / "forbidden.json", root / "forbidden", root / "results")

    def test_distinguishes_task_labels_and_metrics_from_six_way(self):
        y = binary_labels(np.arange(6))
        np.testing.assert_array_equal(y, [0, 1, 1, 1, 1, 1])
        m = binary_metrics(y, np.ones(6, dtype=int))
        self.assertEqual(m["confusion"], [[0, 1], [0, 5]])
        self.assertAlmostEqual(m["macro_f1"], 5 / 11)
        with self.assertRaises(ValueError):
            binary_labels([0, 6])
        with self.assertRaises(ValueError):
            binary_metrics([0, 2], [0, 1])

    def test_support_budget_groups_determinism_and_fail_closed(self):
        rows = [
            dict(id=f"{label}_{i}", group_id=f"{label}_{i}", split="train", label=label)
            for label in range(6)
            for i in range(7)
        ]
        chosen = select_binary_support(rows, 5, 11)
        self.assertEqual(len(chosen), 10)
        self.assertEqual(chosen, select_binary_support(rows[::-1], 5, 11))
        lookup = {r["id"]: r for r in rows}
        self.assertEqual(sum(lookup[k]["label"] == 0 for k in chosen), 5)
        self.assertEqual({lookup[k]["label"] for k in chosen}, set(range(6)))
        with self.assertRaises(ValueError):
            select_binary_support([{**r, "split": "dev"} for r in rows], 5, 11)
        with self.assertRaises(ValueError):
            select_binary_support(rows, 8, 11)

    def test_all_binary_heads_replay_without_query_labels(self):
        rng = np.random.default_rng(11)
        v, t = [rng.normal(size=(24, 8)) for _ in range(2)]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        y = np.tile([0, 1], 12)
        anchors = group_anchors(rng.normal(size=(6, 8)))
        for method in ["image", "title", "vt_raw", "vtr_raw", "vtr_block", "semantic_covariance"]:
            model = fit_binary(v, t, y, method, 1, anchors, anchors)
            a = predict_binary(model, v, t)
            self.assertEqual(a["logits"].shape, (24, 2))
            before = a["logits"].copy()
            binary_metrics(y[::-1], a["logits"].argmax(1))
            np.testing.assert_array_equal(before, predict_binary(model, v, t)["logits"])
            if a["branches"] is not None:
                np.testing.assert_allclose(a["branches"].sum(1), a["logits"], atol=1e-8)
