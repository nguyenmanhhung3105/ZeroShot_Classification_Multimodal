import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from fakeddit_v3.cohort_quality import revise_quality
from fakeddit_v3.common import file_hash, read_json
from fakeddit_v3.dataset import SOURCES, build_dataset, read_split, word_audit, word_count
from fakeddit_v3.encoding import SyntheticEncoder, build_cache
from fakeddit_v3.evaluation import partition_validate
from fakeddit_v3.workflow import feature_block


class QualityTests(unittest.TestCase):
    def test_word_versions_spelling_offsets_and_ordinary_english(self):
        text = "See e x t r a a t h i c c today"
        audit = word_audit(text)
        self.assertEqual(audit["count"], 3)
        self.assertEqual(word_count(text), 13)  # Historical v1 remains replayable.
        for run in audit["spaced_letter_runs"]:
            self.assertEqual(text[run["start"] : run["end"]], run["text"])
        self.assertEqual(word_count("don't state-of-the-art ... 123", "english_words_v2"), 5)
        self.assertEqual(word_count("I am a real person", "english_words_v2"), 5)
        self.assertEqual(word_count("U S A news today", "english_words_v2"), 3)
        self.assertEqual(word_count("a b cat dog here", "english_words_v2"), 5)
        self.assertEqual(word_count("a, b, c, news today", "english_words_v2"), 5)
        with self.assertRaises(ValueError):
            word_count("one two three", "unknown")

    def parent(self, root):
        images = root / "input_images"
        images.mkdir()
        sources = {}
        for split, name in SOURCES.items():
            path = root / name
            sources[split] = str(path)
            with path.open("w") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["id", "clean_title", "6_way_label"])
                for label in range(6):
                    for index in range(12):
                        key = f"{split}_{label}_{index}"
                        title = (
                            f"ordinary {split} headline label {chr(97 + label)} item {chr(97 + index)} today"
                        )
                        if key == "dev_0_0":
                            title = "e x t r a a t h i c c"
                        writer.writerow([key, title, label])
                        n = list(SOURCES).index(split) * 72 + label * 12 + index
                        Image.new("RGB", (5, 5), (n % 256, n // 256, 8)).save(
                            images / (key + ".jpg"), format="PNG"
                        )
        return build_dataset(
            dict(
                cohort="fakeddit_min5words_v3",
                text_field="clean_title",
                min_words=5,
                word_rule="english_words_v1",
                synthetic=True,
                image_root=str(images),
                image_pattern="{id}.jpg",
                sources=sources,
            ),
            root / "parent",
        )

    def test_revision_no_test_read_no_overwrite_no_refill_preserves_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self.parent(root)
            original = file_hash(root / "parent/manifest.json")
            dev, labels, _ = read_split(root / "parent", "dev")
            roles = partition_validate([{**r, "label": y["label"]} for r, y in zip(dev, labels, strict=True)])
            evidence = root / "review.json"
            evidence.write_text('{"id":"train_0_0","observation":"synthetic advertisement"}')
            config = dict(
                version="fakeddit_quality_v1",
                word_rule="english_words_v2",
                min_words=5,
                splits=["train", "dev"],
                replacement_policy="no_refill",
                reserve_bytes=0,
                source=str(root / "parent"),
                parent_cohort_fingerprint=manifest["cohort_fingerprint"],
                cohort="synthetic_quality_v33",
                image_exclusions=[
                    dict(
                        id="train_0_0",
                        reason="NON_CONTENT_AD_IMAGE",
                        evidence_file=str(evidence),
                        evidence_sha256=file_hash(evidence),
                    )
                ],
            )
            real_open = Path.open

            def guarded(path, *args, **kwargs):
                if path.is_relative_to(root / "parent/test"):
                    raise AssertionError("Test was opened")
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", guarded):
                report = revise_quality(config, root / "new")
            self.assertEqual(report["counts"]["train"]["removed"], 1)
            self.assertEqual(report["counts"]["dev"]["removed"], 1)
            self.assertEqual(report["replacements"], 0)
            rows, _, new = read_split(root / "new", "dev")
            self.assertNotIn("dev_0_0", {r["id"] for r in rows})
            self.assertEqual(
                read_json(root / "new/validate_roles.json"),
                {k: v for k, v in roles.items() if k != "dev_0_0"},
            )
            self.assertNotEqual(new["cohort_fingerprint"], manifest["cohort_fingerprint"])
            self.assertEqual(file_hash(root / "parent/manifest.json"), original)
            self.assertFalse((root / "new/test").exists())
            build_cache(SyntheticEncoder(), rows, new["cohort"], root / "new_cache")
            expected_ids = [r["id"] for r in rows if roles[r["id"]] == "dev_model"]
            block = feature_block(root / "new", root / "new_cache", "dev", role="dev_model")
            self.assertEqual(block["ids"], expected_ids)
            build_cache(SyntheticEncoder(), dev, manifest["cohort"], root / "old_cache")
            with self.assertRaisesRegex(ValueError, "Cache/dataset ID mismatch"):
                feature_block(root / "new", root / "old_cache", "dev", role="dev_model")
            with self.assertRaises(FileExistsError):
                revise_quality(config, root / "new")
            evidence.write_text("changed")
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                revise_quality(config, root / "invalid")
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
