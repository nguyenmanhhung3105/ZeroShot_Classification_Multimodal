import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from fakeddit_v3.common import read_json, verify_files
from fakeddit_v3.vlm_reference import classification_prompt, label_token_ids, restrict_scores
from tools.prepare_vlm_probe import execute
from tools.review_vlm_probe import checked_records


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(text) - 65]


class VLMReferenceTests(unittest.TestCase):
    def test_preparation_keeps_ground_truth_out_of_worker_packet(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "synthetic.png"
            Image.new("RGB", (8, 8), "red").save(image)
            ids = [f"fake_{i}" for i in range(24)]
            rows = [
                dict(
                    id=key,
                    image=str(image),
                    image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                    text="five words are present here",
                )
                for key in ids
            ]
            block = dict(ids=ids, labels=np.repeat(np.arange(6), 4), cohort="synthetic", fingerprint="fake")
            with (
                patch("tools.prepare_vlm_probe.feature_block", return_value=block),
                patch("tools.prepare_vlm_probe.read_split", return_value=(rows, [], {})),
            ):
                execute("configs/fakeddit_v3/qwen_zero_probe_v1.json", root / "prepared")
                with self.assertRaises(FileExistsError):
                    execute("configs/fakeddit_v3/qwen_zero_probe_v1.json", root / "prepared")
            verify_files(root / "prepared")
            packet = read_json(root / "prepared/inputs.json")
            self.assertEqual(len(packet["samples"]), 24)
            for row in packet["samples"]:
                self.assertEqual(set(row), {"id", "image", "image_sha256", "title", "text_sha256"})
            self.assertNotIn("truth", packet)

    def test_original_unicode_title_and_task_labels_are_preserved(self):
        title = "Không phải người thật — ảnh này nói gì?"
        prompt, labels = classification_prompt(title, "6way")
        self.assertIn(title, prompt)
        self.assertEqual(len(labels), 6)
        self.assertIn("No explanation", prompt)
        _, labels = classification_prompt(title, "2way")
        self.assertEqual(labels, ["Real", "Fake"])
        self.assertNotIn(title, classification_prompt(title, "6way", include_title=False)[0])

    def test_restricted_first_token_scores_and_invalid_tokens(self):
        ids = label_token_ids(FakeTokenizer(), 6)
        r = restrict_scores([-5, -4, -3, -2, -1, -6], ids)
        self.assertEqual(r["predicted_label"], 4)
        self.assertAlmostEqual(sum(r["restricted_scores"]), 1)
        self.assertEqual(r["evidence_status"], "not_computed")
        with self.assertRaises(ValueError):
            restrict_scores([float("nan")], [0])

    def test_reviewer_rejects_missing_duplicated_and_changed_predictions(self):
        row = dict(
            id="synthetic", title="A synthetic five word title", image_sha256="img", text_sha256="text"
        )
        packet = dict(samples=[row], ablation_ids=[], config=dict(tasks=["2way"], prompt_version="fake"))
        record = dict(
            id=row["id"],
            task="2way",
            mode="joint",
            labels=["Real", "Fake"],
            image_sha256="img",
            original_title_sha256="text",
            prompt_version="fake",
            **restrict_scores([-2, -1], [0, 1]),
        )
        self.assertEqual(checked_records(packet, [record]), [record])
        for records in [
            [],
            [record, record],
            [{**record, "predicted_label": 0}],
            [{**record, "image_sha256": "changed"}],
        ]:
            with self.assertRaises(ValueError):
                checked_records(packet, records)
