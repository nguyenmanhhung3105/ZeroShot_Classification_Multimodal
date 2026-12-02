import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.common import read_json, seal_files, verify_files, write_json
from fakeddit_v3.evaluation import binary_metrics_from_six


class BinaryTests(unittest.TestCase):
    def test_runner_replays_sealed_dev_and_refuses_overwrite_or_other_roles(self):
        evaluate = runpy.run_path(str(Path(__file__).parents[1] / "tools/evaluate_binary.py"))["evaluate"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            folder = source / "image/fixed"
            folder.mkdir(parents=True)
            write_json(
                source / "config.json", dict(query_role="dev_model", test_enabled=False, methods=["image"])
            )
            write_json(source / "identity.json", dict(cohort="SYNTHETIC"))
            write_json(source / "ids.json", [str(i) for i in range(6)])
            write_json(source / "labels.json", list(range(6)))
            np.savez(folder / "scores.npz", scores=np.eye(6))
            seal_files(source)
            result = evaluate(source, root / "out")
            self.assertEqual(result["image"]["macro_f1"]["mean"], 1)
            verify_files(root / "out")
            self.assertFalse(read_json(root / "out/identity.json")["weights_loaded"])
            with self.assertRaises(FileExistsError):
                evaluate(source, root / "out")
            write_json(
                source / "config.json", dict(query_role="cal_fit", test_enabled=False, methods=["image"])
            )
            seal_files(source)
            with self.assertRaises(ValueError):
                evaluate(source, root / "forbidden")

    def test_mapping_and_macro_average_use_two_classes(self):
        result = binary_metrics_from_six([0, 0, 1, 2], [0, 1, 2, 0])
        self.assertEqual(result["confusion"], [[1, 1], [1, 1]])
        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(result["balanced_accuracy"], 0.5)

    def test_fake_subclass_errors_are_binary_correct(self):
        result = binary_metrics_from_six([0, 1, 2, 3, 4, 5], [0, 5, 4, 2, 1, 3])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["macro_f1"], 1)

    def test_majority_accuracy_does_not_imply_real_recall(self):
        result = binary_metrics_from_six([0, 1, 2, 3, 4, 5], [1] * 6)
        self.assertAlmostEqual(result["accuracy"], 5 / 6)
        self.assertEqual(result["recall"], [0, 1])
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 5 / 11)

    def test_invalid_six_way_labels_rejected(self):
        with self.assertRaises(ValueError):
            binary_metrics_from_six([0, 6], [0, 1])
