import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fakeddit_v3.common import file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from tools.pilot_phrase_grounding import execute, prepare
from tools.review_phrase_grounding import execute as review


class PhrasePilotTests(unittest.TestCase):
    def test_synthetic_pipeline_budget_replay_integrity_and_no_overwrite(self):
        rng = np.random.default_rng(23)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            glob, local, output = [root / p for p in ["global", "local", "output"]]
            glob.mkdir()
            local.mkdir()
            lock = dict(
                checkpoint_sha256="fake",
                tokenizer_files={"fake": "fake"},
                model_config_sha256="fake",
                preprocessing="synthetic",
            )
            inputs = [dict(id=str(i), text="not New York") for i in range(6)]
            config = dict(
                test_enabled=False,
                image_encodings=0,
                global_fraction=0.5,
                relation_weight=0.25,
                maximum_text_encodings=12,
                seeds=[11],
                samples=[
                    dict(**r, spans=[[0, 3], [4, 12]], protected_spans=[[0, 3], [4, 12]]) for r in inputs
                ],
            )
            vectors = unit(rng.normal(size=(6, 8)))
            ctx = unit(rng.normal(size=(36, 8))).reshape(6, 6, 8)
            blank = unit(rng.normal(size=(6, 8)))
            base = rng.normal(size=(6, 6, 6))
            relation = np.einsum("id,jcd->ijc", vectors, ctx) - (vectors @ blank.T)[:, None]
            np.savez_compressed(
                glob / "scores.npz",
                image_features=vectors,
                conditioned_embeddings=ctx,
                blank_embeddings=blank,
                base_all_pairs=base,
                relation_all_pairs=relation,
            )
            write_json(glob / "inputs.json", inputs)
            write_json(glob / "plan.json", dict(test_opened=False, cohort="synthetic"))
            write_json(glob / "encoder.json", lock)
            seal_files(glob)
            regions = unit(rng.normal(size=(24, 8))).reshape(6, 4, 8)
            np.savez_compressed(local / "scores.npz", region_features=regions)
            write_json(
                local / "regions.json",
                [dict(id=str(i), box=[k, 0, k + 1, 1]) for i in range(6) for k in range(4)],
            )
            write_json(
                local / "plan.json",
                dict(
                    test_opened=False, cohort="synthetic", source_scores_sha256=file_hash(glob / "scores.npz")
                ),
            )
            seal_files(local)
            config_path = root / "config.json"
            write_json(config_path, config)
            calls = []

            class FakeEncoder:
                metadata = lock

                def encode_texts(self, texts):
                    calls.extend(texts)
                    return unit(np.array([np.arange(8) + len(t) + 1 for t in texts], dtype=float))

            def read(path):
                return lock if str(path).endswith("runtime-lock.json") else read_json(path)

            with patch("tools.pilot_phrase_grounding.read_json", side_effect=read):
                execute(glob, local, config_path, output, FakeEncoder)
                verify_files(output)
                self.assertEqual(len(calls), 12)
                self.assertIsNone(read_json(output / "report.json")["semantic_accuracy"])
                with np.load(output / "scores.npz") as saved:
                    np.testing.assert_allclose(
                        saved["combined_all_pairs"], 0.75 * base + 0.25 * saved["relation_all_pairs"]
                    )
                    # Independent reconstruction from saved phrase features.
                    phrases = saved["phrase_embeddings"][:2]
                    selected = (regions[0] @ phrases.T).argmax(0)
                    np.testing.assert_array_equal(selected, saved["selected_regions_0_0"])
                    q = regions[0, selected].mean(0) @ (ctx[0] - blank).T
                    np.testing.assert_allclose(
                        saved["relation_all_pairs"][0, 0], 0.5 * relation[0, 0] + 0.5 * q, atol=1e-7
                    )
                review(output, glob, local, root / "review")
                verified = read_json(root / "review/review.json")
                self.assertEqual(verified["replayed_pair_matrices"], 36)
                self.assertFalse(verified["promotion_approved"])
                self.assertEqual(len(verified["random_region_controls"]), 1)
                with self.assertRaises(FileExistsError):
                    execute(glob, local, config_path, output, FakeEncoder)
            config["maximum_text_encodings"] = 11
            with self.assertRaisesRegex(ValueError, "budget"):
                prepare(glob, local, config)
            (glob / "inputs.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(glob, local, config)


if __name__ == "__main__":
    unittest.main()
