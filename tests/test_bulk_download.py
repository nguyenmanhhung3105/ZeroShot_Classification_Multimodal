import csv
import io
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from PIL import Image

from fakeddit_v3.bulk_download import download_cohort
from fakeddit_v3.dataset import SOURCES


class BulkDownloadTests(unittest.TestCase):
    def test_corrupt_download_is_retried_for_same_id(self):
        calls = []

        def fetch(url, path):
            calls.append(url)
            return self.fetch(url, path)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.config(root)
            download_cohort(cfg, root / "out", fetch=fetch)
            path = root / "out/images/tr/train.jpg"
            path.write_bytes(b"corrupt")
            result = download_cohort(cfg, root / "out", fetch=fetch)
            self.assertEqual(result["downloaded"], 3)
            self.assertEqual(calls.count("https://example.com/train"), 2)
            self.assertTrue(path.with_suffix(".unverified").exists())

    def test_disk_reserve_pauses_without_fetching(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.config(root)
            cfg["reserve_bytes"] = 10**18

            def forbidden(*args):
                raise AssertionError("must not fetch without free disk")

            result = download_cohort(cfg, root / "out", fetch=forbidden)
            self.assertEqual(result["status"], "paused_disk_reserve")
            self.assertEqual(result["pending"], 3)

    def config(self, root):
        sources = {}
        for split, name in SOURCES.items():
            p = root / name
            sources[split] = str(p)
            with p.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["id", "clean_title", "6_way_label", "image_url"], delimiter="\t"
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "id": split,
                        "clean_title": "This title contains at least five words",
                        "6_way_label": 0,
                        "image_url": "https://example.com/" + split,
                    }
                )
                writer.writerow(
                    {
                        "id": split + "_short",
                        "clean_title": "just four small words",
                        "6_way_label": 1,
                        "image_url": "https://example.com/short",
                    }
                )
        return {
            "version": "fakeddit_min5_download_v1",
            "min_words": 5,
            "text_field": "clean_title",
            "sources": sources,
            "workers": 2,
            "attempts": 2,
            "reserve_bytes": 0,
        }

    def fetch(self, url, path):
        stream = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(stream, format="JPEG")
        path.write_bytes(stream.getvalue())
        return {"final_url": url, "http_status": 200}

    def test_all_three_splits_min5_resume_without_redownload(self):
        calls = []

        def fetch(url, path):
            calls.append(url)
            return self.fetch(url, path)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.config(root)
            first = download_cohort(cfg, root / "out", fetch=fetch, stop_after=1)
            self.assertEqual(first["total"], 3)
            self.assertEqual(first["downloaded"], 1)
            last = download_cohort(cfg, root / "out", fetch=fetch)
            self.assertEqual(last["status"], "completed")
            self.assertEqual(last["downloaded"], 3)
            self.assertEqual(len(calls), 3)
            self.assertEqual(last["min_words"], 5)
            self.assertFalse(last["test_evaluated"])

    def test_permanent_failure_not_replaced_and_transient_retry(self):
        calls = {}

        def fetch(url, path):
            calls[url] = calls.get(url, 0) + 1
            if url.endswith("train"):
                raise HTTPError(url, 404, "gone", {}, None)
            if url.endswith("dev") and calls[url] == 1:
                raise TimeoutError("retry same URL")
            return self.fetch(url, path)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            r = download_cohort(self.config(root), root / "out", fetch=fetch, retry_delay=0)
            self.assertEqual(r["failed"], 1)
            self.assertEqual(r["downloaded"], 2)
            self.assertEqual(r["status"], "completed_with_failures")
            self.assertEqual(calls["https://example.com/train"], 1)
            self.assertEqual(calls["https://example.com/dev"], 2)
            self.assertTrue((root / "out/failures.jsonl").is_file())

    def test_rejects_changed_source_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg = self.config(root)
            download_cohort(cfg, root / "out", fetch=self.fetch)
            with Path(cfg["sources"]["train"]).open("a") as stream:
                stream.write("\n")
            with self.assertRaises(ValueError):
                download_cohort(cfg, root / "out", fetch=self.fetch)


if __name__ == "__main__":
    unittest.main()
