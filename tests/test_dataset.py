import csv
import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path

from jsonschema import validate

from fakeddit_v3.dataset import build_dataset, read_split
from fakeddit_v3.smoke import fixture


class DatasetTests(unittest.TestCase):
    def test_sharded_image_layout(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture(Path(d) / "input")
            root = Path(config["image_root"])
            for image in list(root.glob("*.jpg")):
                target = root / image.stem[:2] / image.name
                target.parent.mkdir(exist_ok=True)
                image.rename(target)
            config["image_pattern"] = "{prefix}/{id}.jpg"
            build_dataset(config, Path(d) / "dataset")
            rows, _, _ = read_split(Path(d) / "dataset", "train")
            self.assertEqual(len(rows), 12)
            self.assertTrue(all(r["image_relative"] == r["id"][:2] + "/" + r["id"] + ".jpg" for r in rows))

    def test_streaming_builder_and_schemas(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture(Path(d) / "input")
            out = Path(d) / "dataset"
            manifest = build_dataset(config, out)
            schema = json.loads(files("fakeddit_v3").joinpath("schemas/dataset.json").read_text())
            validate(manifest, schema)
            rows, labels, _ = read_split(out, "train")
            self.assertEqual(len(rows), 12)
            for name, records in [("sample", rows), ("label", labels)]:
                for record in records:
                    validate(record, {"$ref": f"#/$defs/{name}", "$defs": schema["$defs"]})
            with self.assertRaises(ValueError):
                read_split(out, "test")
            with self.assertRaises(FileExistsError):
                build_dataset(config, out)
            config["synthetic"] = False
            with self.assertRaises(ValueError):
                build_dataset(config, Path(d) / "forbidden")

    def test_cross_split_and_conflicting_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture(Path(d) / "input")
            image = Path(config["image_root"])
            # An image links train and dev; a shared title extends that component transitively.
            (image / "dev_0_0.jpg").write_bytes((image / "train_0_0.jpg").read_bytes())
            train = Path(config["sources"]["train"])
            with train.open(newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            rows[1]["clean_title"] = rows[0]["clean_title"]
            rows[2]["clean_title"] = rows[3]["clean_title"]  # same class; within-split duplicate
            rows[4]["clean_title"] = rows[6]["clean_title"]  # conflicting classes
            rows[8]["clean_title"] = "... 123"
            rows[9]["6_way_label"] = "9"
            rows[10]["id"] = "../escape"
            (image / "train_5_1.jpg").write_bytes(b"not an image")
            with train.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            out = Path(d) / "out"
            build_dataset(config, out)
            rejected = [json.loads(line) for line in (out / "rejections.jsonl").read_text().splitlines()]
            reasons = {r["reason"] for r in rejected}
            self.assertTrue(
                {
                    "CROSS_SPLIT_DUPLICATE",
                    "CONFLICTING_DUPLICATE_LABEL",
                    "WITHIN_SPLIT_DUPLICATE",
                    "TITLE_LT_5_WORDS",
                    "INVALID_LABEL",
                    "INVALID_ID",
                    "INVALID_IMAGE",
                }
                <= reasons
            )
            kept, _, _ = read_split(out, "train")
            self.assertNotIn("train_0_1", {r["id"] for r in kept})

    def test_missing_image_and_schema_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture(Path(d) / "input")
            (Path(config["image_root"]) / "train_0_0.jpg").unlink()
            out = Path(d) / "out"
            build_dataset(config, out)
            self.assertIn("MISSING_IMAGE", (out / "rejections.jsonl").read_text())
            Path(config["sources"]["dev"]).write_text("wrong\tcolumns\n")
            failed = Path(d) / "failed"
            with self.assertRaises(ValueError):
                build_dataset(config, failed)
            self.assertFalse(failed.exists())

    def test_restricted_paths(self):
        with tempfile.TemporaryDirectory() as d:
            config = fixture(Path(d) / "input")
            config["image_root"] = str(Path(d) / "dataraw")
            with self.assertRaises(ValueError):
                build_dataset(config, Path(d) / "out")


if __name__ == "__main__":
    unittest.main()
