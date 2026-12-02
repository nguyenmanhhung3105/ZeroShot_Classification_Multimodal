import contextlib
import io
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fakeddit_v3.common import read_json, verify_files
from fakeddit_v3.encoding import SyntheticEncoder, unit


class LegacyReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = runpy.run_path(str(Path(__file__).parents[1] / "tools/try_legacy_references.py"))

    def test_legacy_mean_and_unit_mean_are_distinct_controls(self):
        score = self.module["score_trial"]
        features = np.eye(2, dtype=np.float32)
        vectors = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
        groups = [[0, 1], [2]]
        raw = score(features, vectors, groups, "legacy_mean")
        np.testing.assert_allclose(raw, [[0.5, 1], [0.5, 0]])
        normalized = score(features, vectors, groups, "unit_mean")
        np.testing.assert_allclose(normalized, [[2**-0.5, 1], [2**-0.5, 0]], atol=1e-6)
        np.testing.assert_array_equal(normalized[::-1], score(features[::-1], vectors, groups, "unit_mean"))
        with self.assertRaises(ValueError):
            score(features, vectors, groups, "unknown")

    def test_original_generators_are_reproducible_without_encoder(self):
        prepare = self.module["prepare"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepare(root / "one")
            prepare(root / "two")
            first, second = read_json(root / "one/plan.json"), read_json(root / "two/plan.json")
            self.assertEqual(first, second)
            verify_files(root / "one")
            self.assertFalse(first["image_encoding"])
            self.assertFalse(first["test_enabled"])
            for task in ["2way", "6way"]:
                trials = [t for t in first["trials"] if t["task"] == task]
                self.assertEqual([t["seed"] for t in trials if t["method"] == "waffle"], list(range(7)))
                for t in trials:
                    expected = 3 if t["method"] == "dclip" else 30
                    self.assertTrue(all(len(rows) == expected for rows in t["prompts"].values()))
            with self.assertRaises(FileExistsError):
                prepare(root / "one")

            execute = self.module["execute"]
            fake_lock = {
                key: "SYNTHETIC"
                for key in [
                    "checkpoint_sha256",
                    "tokenizer_files",
                    "model_config_sha256",
                    "context_length",
                    "dtype",
                    "preprocessing",
                ]
            }
            original_read = execute.__globals__["read_json"]

            def metadata_only(path):
                if str(path).endswith("assets/runtime-lock.json"):
                    return fake_lock
                if str(path).endswith("dev_cache/metadata.json"):
                    return {"identity": {"encoder": fake_lock}}
                return original_read(path)

            rng = np.random.default_rng(18)
            block = dict(
                ids=[str(i) for i in range(1497)],
                labels=np.arange(1497) % 6,
                v=unit(rng.normal(size=(1497, 8))),
                cohort=first["cohort"],
            )
            with (
                patch.dict(
                    execute.__globals__,
                    read_json=metadata_only,
                    feature_block=lambda *_a, **_k: block,
                    MetaCLIPEncoder=lambda *_a, **_k: SyntheticEncoder(),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                execute(root / "one", root / "execution", batch_size=128)
            verify_files(root / "execution")
            report = read_json(root / "execution/comparison.json")
            self.assertEqual(len(report), 8)
            for name, value in report.items():
                self.assertEqual(len(value["runs"]), 7 if "waffle" in name else 1)
                self.assertEqual(sum(value["runs"][0]["metrics"]["support"]), 1497)
