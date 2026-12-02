import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from fakeddit_v3.common import file_hash, read_json, seal_files, verify_files, write_json
from fakeddit_v3.encoding import unit
from fakeddit_v3.legacy_fusion import batch_stata
from tools.compare_image_legacy_dev import execute, load_old_dev


class OldDevImageTests(unittest.TestCase):
    def test_same_ids_mapping_parity_replay_and_forbidden_arrays_not_loaded(self):
        rng = np.random.default_rng(67)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            source, features, truth, predictions = [
                root / name for name in ["source", "features", "truth", "predictions"]
            ]
            for p in [source, features, truth, predictions]:
                p.mkdir()
            v = unit(rng.normal(size=(12, 8)))
            old_proto = unit(rng.normal(size=(2, 8)))
            a = unit(unit(old_proto[[1, 0]]))
            ids = [str(i) for i in range(12)]
            y = np.arange(12) % 6
            posterior = batch_stata(unit(v), a, 0, batch_size=75, max_iter=1)
            np.savez(
                source / "replay_scores.npz",
                global_features=v,
                ids=ids,
                labels=(y == 0).astype(int),
                image_prototypes=old_proto,
                class_names=["fake", "real"],
                p_clip_image=softmax(100 * unit(v) @ a.T, axis=1)[:, [1, 0]],
                p_stata_image_s0=posterior["posterior"][:, [1, 0]],
                groups_s0=posterior["groups"],
                title_features=np.array([{"forbidden": True}], dtype=object),
                train_image=np.array([{"forbidden": True}], dtype=object),
            )
            cohort = dict(cohort_sha256="SYNTHETIC", split="dev")
            meta = dict(
                split="dev",
                mode="full",
                samples=12,
                cohort=cohort,
                model_runtime={"fake": True},
                output_sha256={"replay_scores.npz": file_hash(source / "replay_scores.npz")},
            )
            write_json(source / "run.json", meta)
            write_json(source / "completed.json", dict(run_sha256=file_hash(source / "run.json")))
            np.savez(
                features / "features.npz",
                dev_image=v,
                dev_ids=ids,
                train_image=np.array([{"forbidden": True}], dtype=object),
            )
            fhash = file_hash(features / "features.npz")
            write_json(features / "run.json", dict(output_sha256={"features.npz": fhash}))
            write_json(truth / "plan.json", dict(cohort=cohort, source_features_sha256=fhash))
            write_json(truth / "ids.json", ids)
            write_json(truth / "labels.json", y.tolist())
            seal_files(truth)
            cfg = dict(
                historical_binary=str(source),
                legacy_features=str(features),
                legacy_truth=str(truth),
                legacy_predictions=str(predictions),
                expected_samples=12,
                expected_cohort_sha256="SYNTHETIC",
                test_enabled=False,
                grouping_seeds=[0],
                stata=dict(batch_size=75, max_iter=1, neighbors=3),
            )
            block = load_old_dev(cfg)
            np.testing.assert_array_equal(block["labels"], y)
            six = unit(rng.normal(size=(6, 8))) * np.linspace(0.3, 0.9, 6)[:, None]
            predicted = (unit(v) @ six.T).argmax(1)
            lines = ["task\tmethod\tseed\tid\ttruth\tpredicted\n"]
            lines += [
                f"6way\tbaseline_image\t\t{k}\t{label}\t{p}\n"
                for k, label, p in zip(ids, y, predicted, strict=True)
            ]
            (predictions / "predictions.tsv").write_text("".join(lines))
            seal_files(predictions)
            write_json(root / "config.json", cfg)
            banks = {
                task: [
                    dict(
                        family="historical_profile",
                        prompt_seed=None,
                        raw=six if task == "6way" else block["old_binary"],
                        anchor=unit(six if task == "6way" else block["old_binary"]),
                    )
                ]
                for task in ["2way", "6way"]
            }
            with patch("tools.compare_image_legacy_dev.load_banks", return_value=banks):
                execute(root / "config.json", root / "run")
                with self.assertRaises(FileExistsError):
                    execute(root / "config.json", root / "run")
            verify_files(root / "run")
            self.assertFalse(read_json(root / "run" / "plan.json")["title_arrays_loaded"])
            (features / "features.npz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_old_dev(cfg)
