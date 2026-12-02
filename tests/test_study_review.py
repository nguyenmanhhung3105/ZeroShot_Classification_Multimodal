import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fakeddit_v3.common import read_json, seal_files, write_json
from fakeddit_v3.evaluation import run_grid


class StudyReviewTests(unittest.TestCase):
    def test_all_heads_replay_same_support_and_reject_wrong_report(self):
        review = runpy.run_path(str(Path(__file__).parents[1] / "tools/review_study.py"))["review"]
        rng = np.random.default_rng(71)

        def block(split):
            return dict(
                ids=[f"{split}_{i}" for i in range(12)],
                group_ids=[f"{split}_{i}" for i in range(12)],
                v=rng.normal(size=(12, 4)).astype("float32"),
                t=rng.normal(size=(12, 4)).astype("float32"),
                labels=np.arange(12) % 6,
                split=split,
                role="dev_model" if split == "dev" else None,
                cohort="synthetic",
                backbone="fake",
                synthetic=True,
            )

        config = dict(
            synthetic=True, seeds=[11, 23], quota=1, epochs=1, learning_rates=[0.001], weight_decays=[0.001]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_grid(block("train"), block("dev"), config, root / "source")
            self.assertEqual(review(root / "source", root / "review"), 14)
            with self.assertRaises(FileExistsError):
                review(root / "source", root / "review")
            summary = read_json(root / "source/comparison.json")
            summary["methods"]["gated"]["runs"][0]["metrics"]["accuracy"] = 2
            write_json(root / "source/comparison.json", summary)
            seal_files(root / "source")
            with self.assertRaisesRegex(ValueError, "Metric replay mismatch"):
                review(root / "source", root / "bad")
