import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fakeddit_v3.common import file_hash, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit


class LegacyCohortComparisonTests(unittest.TestCase):
    def test_dev_only_replay_and_corrupt_feature_guard(self):
        module = runpy.run_path(str(Path(__file__).parents[1] / "tools/compare_legacy_cohort.py"))
        run = module["run"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = (
                root
                / "archive/legacy_v2_20261129/results/final/kaggle/fakeddit_fewshot_support_min5_f3fa1b84f8d6/run"
            )
            prior = root / "artifacts/fakeddit_v3/cross_cohort_trials/v1_on_legacy_min5_20261130"
            source.mkdir(parents=True)
            prior.mkdir(parents=True)
            rng = np.random.default_rng(13)
            v, t = unit(rng.normal(size=(3000, 8))), unit(rng.normal(size=(3000, 8)))
            ids = [str(i) for i in range(3000)]
            # Accessing this train array would fail under allow_pickle=False.
            np.savez(
                source / "features.npz",
                dev_image=v,
                dev_title=t,
                dev_ids=ids,
                train_image=np.array([{"forbidden": True}], dtype=object),
            )
            runtime = dict(
                architecture="ViT-H-14-worldwide-quickgelu",
                tokenizer="facebook/xlm-v-base",
                context_length=77,
                dtype="torch.float32",
                pretrained="metaclip2_worldwide",
                image_size=[224, 224],
            )
            meta = dict(
                split="dev",
                samples=3000,
                mode="full",
                dev_cohort={"id": "SYNTHETIC"},
                output_sha256={"features.npz": file_hash(source / "features.npz")},
                model_runtime=runtime,
            )
            write_json(source / "run.json", meta)
            write_json(source / "completed.json", dict(run_sha256=file_hash(source / "run.json")))
            write_json(
                prior / "plan.json",
                dict(cohort=meta["dev_cohort"], source_features_sha256=meta["output_sha256"]["features.npz"]),
            )
            write_json(prior / "ids.json", ids)
            write_json(prior / "labels.json", (np.arange(3000) % 6).tolist())
            seal_files(prior)
            proto = dict(
                image=unit(rng.normal(size=(18, 8))).reshape(6, 3, 8),
                title=unit(rng.normal(size=(18, 8))).reshape(6, 3, 8),
                metadata={"identity": {"encoder": runtime}},
            )
            with patch.dict(
                run.__globals__, Path=lambda value: root / value, load_prototypes=lambda *_: proto
            ):
                result = run(root / "out")
                self.assertEqual(len(result), 8)
                verify_files(root / "out")
                self.assertEqual(sum(result["prototype_vt"]["six_way"]["support"]), 3000)
                with self.assertRaises(FileExistsError):
                    run(root / "out")
                (source / "features.npz").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    run(root / "bad")
