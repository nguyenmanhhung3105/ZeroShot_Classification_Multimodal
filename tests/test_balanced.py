import csv
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from jsonschema import Draft202012Validator
from PIL import Image

from fakeddit_v3.balanced import acquire_balanced, plan_balanced, revise_balanced
from fakeddit_v3.bulk_download import download_cohort
from fakeddit_v3.common import digest, file_hash, read_json, seal_files, write_json
from fakeddit_v3.dataset import SOURCES, read_split


class BalancedTests(unittest.TestCase):
    def test_relocated_cohort_resolves_images_without_changing_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=4)
            original = root / "original"
            acquire_balanced(plan, original, fetch=self.fetch, reserve_bytes=0)
            identity = file_hash(original / "manifest.json")
            moved = root / "kaggle_input"
            original.rename(moved)
            rows, _, _ = read_split(moved, "train")
            for row in rows:
                self.assertEqual(Path(row["image"]), (moved / row["image_relative"]).resolve())
                self.assertEqual(file_hash(row["image"]), row["image_sha256"])
            self.assertEqual(file_hash(moved / "manifest.json"), identity)

    def test_relocated_cohort_rejects_absolute_and_escaping_image_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=4)
            out = root / "dataset"
            acquire_balanced(plan, out, fetch=self.fetch, reserve_bytes=0)
            sample_path = out / "train/samples.jsonl"
            rows = [json.loads(line) for line in sample_path.read_text().splitlines()]
            for relative in ["../outside.jpg", str(root / "outside.jpg")]:
                with self.subTest(relative=relative):
                    rows[0]["image_relative"] = relative
                    sample_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                    manifest = read_json(out / "manifest.json")
                    manifest["split_files"]["train"]["samples.jsonl"] = file_hash(sample_path)
                    manifest.pop("cohort_fingerprint")
                    manifest["cohort_fingerprint"] = digest(manifest)
                    write_json(out / "manifest.json", manifest)
                    with self.assertRaisesRegex(ValueError, "Image path escape"):
                        read_split(out, "train")

    def test_context_revision_reuses_images_and_explicitly_replaces_overlong_id(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=4)
            old = acquire_balanced(plan, root / "old", fetch=self.fetch, reserve_bytes=0)
            bad = old["selected_ids"]["test"][2]
            context = root / "context"
            context.mkdir()
            counts = {r["id"]: 10 for rows in plan["buckets"].values() for r in rows}
            counts[bad] = 87
            write_json(
                context / "audit.json",
                dict(
                    plan_fingerprint=plan["fingerprint"],
                    context_length=77,
                    counts=counts,
                    tokenizer_files={"fake": "synthetic"},
                    over_context={bad: 87},
                ),
            )
            seal_files(context)
            revised = revise_balanced(plan, root / "old", context)
            self.assertFalse(any(r["id"] == bad for rs in revised["buckets"].values() for r in rs))
            calls = []

            def fetch(url, path):
                calls.append(url)
                return self.fetch(url, path)

            out = acquire_balanced(revised, root / "new", fetch=fetch, reserve_bytes=0)
            self.assertTrue(out["ready"])
            self.assertEqual(len(calls), 1)
            self.assertNotIn(bad, out["selected_ids"]["test"])
            manifest = read_json(root / "new/manifest.json")
            schema = read_json(Path(__file__).resolve().parents[1] / "src/fakeddit_v3/schemas/balanced.json")
            Draft202012Validator(schema).validate(manifest)
            self.assertEqual(manifest["context_audit"]["context_length"], 77)

    def source(self, root):
        sources = {}
        for split, name in SOURCES.items():
            p = root / name
            sources[split] = str(p)
            with p.open("w", newline="") as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["id", "clean_title", "6_way_label", "image_url"])
                for label in range(6):
                    for i in range(4):
                        key = f"{split}_{label}_{i}"
                        w.writerow(
                            [
                                key,
                                f"Unique {split} title number {chr(97 + label)} variant {chr(97 + i)} here",
                                label,
                                "https://example.com/" + key,
                            ]
                        )
                w.writerow(
                    [
                        split + "_shared",
                        "Shared exact title across official source splits",
                        0,
                        "https://example.com/shared",
                    ]
                )
        config = dict(
            version="fakeddit_min5_download_v1",
            min_words=5,
            text_field="clean_title",
            sources=sources,
            workers=1,
            attempts=1,
            reserve_bytes=0,
        )
        download_cohort(config, root / "pool", fetch=self.fetch, stop_after=1)
        return root / "pool"

    def fetch(self, url, path):
        n = sum((i + 1) * ord(c) for i, c in enumerate(url))
        Image.new("RGB", (12, 12), (n % 256, (n // 256) % 256, (n // 65536) % 256)).save(path, format="PNG")
        return dict(final_url=url, http_status=200)

    def test_balanced_quota_provenance_no_test_prediction_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pool = self.source(root)
            plan = plan_balanced(pool, quota=2, max_candidates=4)
            self.assertFalse(any(r["id"].endswith("_shared") for rs in plan["buckets"].values() for r in rs))
            result = acquire_balanced(plan, root / "balanced", fetch=self.fetch, reserve_bytes=0)
            self.assertTrue(result["ready"])
            self.assertEqual(set(result["counts"].values()), {2})
            self.assertFalse(result["test_evaluated"])
            rows, labels, manifest = read_split(root / "balanced", "train")
            self.assertEqual(len(rows), 12)
            self.assertEqual(len(labels), 12)
            self.assertTrue(all("label" not in r and r["word_count"] >= 5 for r in rows))
            self.assertEqual(len({r["pixel_sha256"] for r in rows}), 12)
            self.assertEqual(manifest["selection"]["quota_per_class_per_split"], 2)
            with self.assertRaises(FileExistsError):
                acquire_balanced(plan, root / "balanced", fetch=self.fetch, reserve_bytes=0)

    def test_failure_replacement_is_next_whole_sample_same_bucket(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=4)
            bad = plan["buckets"]["test:2"][0]["id"]

            def fetch(url, path):
                if url.endswith("/" + bad):
                    raise HTTPError(url, 404, "gone", {}, None)
                return self.fetch(url, path)

            r = acquire_balanced(plan, root / "out", fetch=fetch, reserve_bytes=0)
            self.assertTrue(r["ready"])
            self.assertNotIn(bad, r["selected_ids"]["test"])
            self.assertEqual(r["counts"]["test:2"], 1)
            receipts = [
                __import__("json").loads(s) for s in (root / "out/receipts.jsonl").read_text().splitlines()
            ]
            self.assertTrue(any(x["id"] == bad and x["status"] == "rejected" for x in receipts))

    def test_pixel_conflict_removes_both_splits_and_refills(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=4)
            keys = {plan["buckets"][s + ":1"][0]["id"] for s in ["train", "dev", "test"]}

            def fetch(url, path):
                if url.rsplit("/", 1)[-1] in keys:
                    Image.new("RGB", (13, 13), "purple").save(path, format="PNG")
                    return dict(final_url=url, http_status=200)
                return self.fetch(url, path)

            r = acquire_balanced(plan, root / "out", fetch=fetch, reserve_bytes=0)
            self.assertTrue(r["ready"])
            self.assertTrue(all(not (keys & set(ids)) for ids in r["selected_ids"].values()))

    def test_shortfall_is_explicit_and_no_dataset_published(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            plan = plan_balanced(self.source(root), quota=1, max_candidates=1)

            def fetch(url, path):
                raise HTTPError(url, 404, "gone", {}, None)

            r = acquire_balanced(plan, root / "out", fetch=fetch, reserve_bytes=0)
            self.assertFalse(r["ready"])
            self.assertTrue(r["missing"])
            self.assertFalse((root / "out/manifest.json").exists())
            self.assertFalse(read_json(root / "out/progress.json")["ready"])
