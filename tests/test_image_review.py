import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fakeddit_v3.common import digest, file_hash, read_json, write_json
from fakeddit_v3.image_review import inspect_image, proposal, refresh_gallery, scan


class ImageReviewTests(unittest.TestCase):
    def test_solid_corrupt_and_colored_isoluminant_content(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (100, 100), "white").save(root / "white.png")
            self.assertIn("SOLID_IMAGE", inspect_image(root / "white.png")["flags"])
            # Similar luminance, different visible RGB; must not repeat the grayscale false positive.
            pixels = np.empty((100, 100, 3), dtype=np.uint8)
            pixels[:50] = [128, 0, 0]
            pixels[50:] = [0, 65, 0]
            Image.fromarray(pixels).save(root / "color.png")
            self.assertNotIn("NEAR_SOLID_IMAGE", inspect_image(root / "color.png")["flags"])
            (root / "bad.jpg").write_bytes(b"not an image")
            self.assertIn("DECODE_FAILED", inspect_image(root / "bad.jpg")["flags"])

    def fixture(self, root):
        dataset = root / "dataset"
        dataset.mkdir()
        (dataset / "images").mkdir()
        split_files = {}
        for split in ["train", "dev"]:
            (dataset / split).mkdir()
            key = split + "01"
            image = dataset / "images" / (key + ".png")
            Image.new("RGB", (100, 100), "white").save(image)
            row = dict(
                id=key,
                split=split,
                text="five words in this title </script>",
                image=str(image),
                image_relative="images/" + image.name,
                image_sha256=file_hash(image),
                word_count=6,
            )
            (dataset / split / "samples.jsonl").write_text(__import__("json").dumps(row) + "\n")
            (dataset / split / "labels.jsonl").write_text(
                __import__("json").dumps(dict(id=key, split=split, label=0)) + "\n"
            )
            split_files[split] = {
                n: file_hash(dataset / split / n) for n in ["samples.jsonl", "labels.jsonl"]
            }
        manifest = dict(
            cohort="fake", split_files=split_files, selection={"replacement": "no_refill"}, test_opened=False
        )
        manifest["cohort_fingerprint"] = digest(manifest)
        write_json(dataset / "manifest.json", manifest)
        return dataset

    def test_scan_is_read_only_and_proposal_requires_reviewed_reason_and_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = self.fixture(root)
            before = {str(p): file_hash(p) for p in dataset.rglob("*") if p.is_file()}
            packet = root / "packet"
            report = scan(dataset, packet)
            self.assertEqual(report["samples"], 2)
            self.assertEqual(report["flagged"], 2)
            self.assertNotIn('</script>"', (packet / "index.html").read_text())
            plan = read_json(packet / "plan.json")
            records = read_json(packet / "records.json")
            refresh_gallery(packet, root / "refreshed")
            self.assertEqual(
                plan["packet_fingerprint"], read_json(root / "refreshed/plan.json")["packet_fingerprint"]
            )
            decisions = dict(
                version="image-quality-decisions-v1",
                packet_fingerprint=plan["packet_fingerprint"],
                cohort=plan["cohort"],
                reviewer="tester",
                decisions=[
                    dict(
                        id="train01",
                        image_sha256=records[0]["image_sha256"],
                        decision="exclude",
                        reason="SOLID_IMAGE",
                        note="Reviewed blank image",
                    )
                ],
            )
            write_json(root / "decisions.json", decisions)
            result = proposal(packet, root / "decisions.json", root / "proposal")
            self.assertEqual(result["excluded"], 1)
            self.assertEqual(result["unreviewed"], 1)
            self.assertTrue(result["dry_run"])
            self.assertEqual(before, {str(p): file_hash(p) for p in dataset.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):
                scan(dataset, packet)
            for field, value in [("reason", ""), ("image_sha256", "wrong")]:
                bad = __import__("copy").deepcopy(decisions)
                bad["decisions"][0][field] = value
                write_json(root / "bad.json", bad)
                with self.assertRaises(ValueError):
                    proposal(packet, root / "bad.json", root / ("bad_" + field))
            bad = __import__("copy").deepcopy(decisions)
            bad["packet_fingerprint"] = "wrong"
            write_json(root / "bad.json", bad)
            with self.assertRaises(ValueError):
                proposal(packet, root / "bad.json", root / "wrong_packet")
