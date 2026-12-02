import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from fakeddit_v3.acquisition import download_candidates, validate_public_url


class AcquisitionTests(unittest.TestCase):
    def image_bytes(self):
        stream = io.BytesIO()
        Image.new("RGB", (16, 16), "red").save(stream, format="JPEG")
        return stream.getvalue()

    def test_rejects_private_or_local_urls(self):
        for url in [
            "file:///etc/passwd",
            "http://127.0.0.1/a",
            "http://localhost/a",
            "http://169.254.169.254/a",
            "https://user:password@example.com/x",
        ]:
            with self.assertRaises(ValueError):
                validate_public_url(url, resolve=False)

    def test_failures_are_logged_and_not_replaced(self):
        calls = []

        def fetch(url, target):
            calls.append(url)
            if url.endswith("bad"):
                raise ValueError("INVALID_IMAGE")
            target.write_bytes(self.image_bytes())
            return {"final_url": url, "http_status": 200}

        plan = {
            "purpose": "integration_only_not_scientific_cohort",
            "records": [
                {"id": "a", "split": "train", "label": 0, "image_url": "https://example.com/a"},
                {"id": "b", "split": "train", "label": 1, "image_url": "https://example.com/bad"},
            ],
        }
        with tempfile.TemporaryDirectory() as d:
            result = download_candidates(plan, Path(d) / "downloads", fetch=fetch, workers=1)
            self.assertEqual(result["succeeded"], 1)
            self.assertEqual(result["failed"], 1)
            self.assertEqual(len(calls), 2)
            self.assertFalse(result["pilot_ready"])
            with self.assertRaises(FileExistsError):
                download_candidates(plan, Path(d) / "downloads", fetch=fetch)

    def test_test_candidates_forbidden(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                download_candidates(
                    {
                        "purpose": "integration_only_not_scientific_cohort",
                        "records": [
                            {"id": "x", "split": "test", "label": 0, "image_url": "https://example.com/x"}
                        ],
                    },
                    Path(d) / "out",
                )


if __name__ == "__main__":
    unittest.main()
