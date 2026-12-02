import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from fakeddit_v3.common import read_json
from fakeddit_v3.dataset import image_identity
from fakeddit_v3.encoding import SyntheticEncoder
from fakeddit_v3.trial import prepare_trial, run_trial


class TrialTests(unittest.TestCase):
    def test_ready_subset_and_support_only_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            records = []
            for split in ["train", "dev"]:
                for label in range(6):
                    key = f"{split}_{label}"
                    path = root / (key + ".png")
                    Image.new("RGB", (8, 8), (label * 30, 20 if split == "train" else 80, 20)).save(path)
                    records.append(
                        {
                            "id": key,
                            "split": split,
                            "label": label,
                            "status": "downloaded",
                            "text": "A unique image title " + key,
                            "text_sha256": key,
                            "image": str(path),
                            "source_file": split + ".tsv",
                            "source_row": 2,
                            **image_identity(path),
                        }
                    )
            report = prepare_trial(
                {"purpose": "integration_only_not_scientific_cohort", "records": records},
                root / "dataset",
                quota=1,
            )
            self.assertTrue(report["ready"])
            self.assertFalse(report["pilot_ready"])
            # Exercise the same training/label wiring without loading a real model in unit tests.
            fake = SyntheticEncoder()
            import types

            fake.model = types.SimpleNamespace(training=False, parameters=lambda: [])
            with (
                patch("fakeddit_v3.trial.MetaCLIPEncoder", return_value=fake),
                patch(
                    "fakeddit_v3.trial.read_json",
                    side_effect=lambda p: {} if str(p) == "FAKE_LOCK" else read_json(p),
                ),
            ):
                result = run_trial(root / "dataset", "FAKE_LOCK", root / "run")
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["heads"]), 7)
            self.assertTrue(all(row["trained_on"] == "train_only" for row in result["heads"].values()))
            self.assertFalse(result["pilot_complete"])
            self.assertFalse(result["real_backbone"])

    def test_refuses_to_claim_ready_when_a_class_is_missing(self):
        records = [
            {
                "id": "x",
                "split": "train",
                "label": 0,
                "status": "downloaded",
                "pixel_sha256": "a",
                "text_sha256": "b",
            }
        ]
        with tempfile.TemporaryDirectory() as d:
            report = prepare_trial(
                {"purpose": "integration_only_not_scientific_cohort", "records": records},
                Path(d) / "trial",
                quota=2,
            )
            self.assertFalse(report["ready"])
            self.assertFalse(report["pilot_ready"])
            self.assertEqual(report["required_per_class_per_split"], 2)

    def test_cross_split_pixels_are_quarantined(self):
        records = [
            {
                "id": str(i),
                "split": s,
                "label": 0,
                "status": "downloaded",
                "pixel_sha256": "same",
                "text_sha256": str(i),
            }
            for i, s in enumerate(["train", "dev"])
        ]
        with tempfile.TemporaryDirectory() as d:
            report = prepare_trial(
                {"purpose": "integration_only_not_scientific_cohort", "records": records},
                Path(d) / "trial",
                quota=1,
            )
            self.assertEqual(report["eligible_counts"], {})
            self.assertEqual(len(report["quarantined_ids"]), 2)


if __name__ == "__main__":
    unittest.main()
