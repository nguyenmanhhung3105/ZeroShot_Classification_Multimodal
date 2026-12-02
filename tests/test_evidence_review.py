import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from fakeddit_v3.common import read_json, seal_files, write_json
from fakeddit_v3.evidence import explain


class EvidenceReviewTests(unittest.TestCase):
    def test_failed_pilot_keeps_completed_records_without_success_claim(self):
        module = runpy.run_path(str(Path(__file__).parents[1] / "tools/pilot_evidence.py"))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "pilot"
            with self.assertRaisesRegex(ValueError, "simulated failure"):
                with module["pilot_output"](out) as stage:
                    write_json(stage / "completed_sample.json", dict(synthetic=True))
                    raise ValueError("simulated failure")
            self.assertTrue((out / "completed_sample.json").is_file())
            self.assertFalse(read_json(out / "failure.json")["complete"])
            with self.assertRaises(FileExistsError):
                with module["pilot_output"](out):
                    pass

    def test_saved_margins_replay_and_tampered_values_fail(self):
        review = runpy.run_path(str(Path(__file__).parents[1] / "tools/review_evidence.py"))["review"]
        pixels = (np.indices((12, 12)).sum(0) % 2 * 255).astype("uint8")
        image = Image.fromarray(np.stack([pixels] * 3, -1))

        def predictor(img, text):
            return dict(logits=np.array([np.asarray(img).var() / 1000, 1, 0, 0, 0, 0]))

        results = [
            explain(
                predictor,
                image,
                "A synthetic title for a test",
                "en",
                budget=49,
                rules=dict(score_kind="fixed_rival_margin", grid_size=g, mask_mode=m),
            )
            for g, m in [(4, "mean"), (4, "blur"), (2, "mean")]
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            write_json(source / "plan.json", dict(ids=["a"], test_opened=False))
            write_json(source / "a.json", dict(results=results, latency_seconds=0))
            seal_files(source)
            self.assertEqual(review(source, root / "review"), 72)
            stored = read_json(source / "a.json")
            stored["results"][0]["interventions"][0]["delta"] += 1
            write_json(source / "a.json", stored)
            seal_files(source)
            with self.assertRaisesRegex(ValueError, "Margin replay mismatch"):
                review(source, root / "tampered")
