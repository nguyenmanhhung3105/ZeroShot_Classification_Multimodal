import hashlib
import io
import runpy
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fakeddit_v3.common import read_json, verify_files, write_json

REPO = Path(__file__).parents[1]


class KaggleSetupTests(unittest.TestCase):
    def test_asset_download_rejects_mismatch_and_never_silently_reuses(self):
        module = runpy.run_path(str(REPO / "tools/kaggle_kernel.py"))
        download = module["download"]
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "FAKE.pt"
            expected = hashlib.sha256(b"synthetic bytes").hexdigest()
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"synthetic bytes")):
                download("https://example.invalid/FAKE", target, expected)
            with patch("urllib.request.urlopen", side_effect=AssertionError("must not download again")):
                download("https://example.invalid/FAKE", target, expected)
            target.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                download("https://example.invalid/FAKE", target, expected)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong")):
                with self.assertRaises(ValueError):
                    download("https://example.invalid/FAKE", Path(d) / "other.pt", expected)

    def test_prepare_job_uses_synthetic_metadata_and_does_not_dispatch(self):
        module = runpy.run_path(str(REPO / "tools/prepare_kaggle.py"))
        prepare = module["prepare"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configs = root / "configs/fakeddit_v3"
            configs.mkdir(parents=True)
            for name in [
                "zeroshot.json",
                "pilot.json",
                "zeroshot_bank.json",
                "zeroshot_v2.json",
                "zeroshot_bank_v2.json",
                "zeroshot_quality_v33.json",
                "zeroshot_v3_all.json",
            ]:
                shutil.copy2(REPO / "configs/fakeddit_v3" / name, configs / name)
            assets = root / "artifacts/fakeddit_v3/assets"
            assets.mkdir(parents=True)
            write_json(
                assets / "runtime-lock.json",
                dict(
                    checkpoint_origin="https://example.invalid/FAKE",
                    checkpoint_sha256="FAKE",
                    tokenizer_files={"config.json": "FAKE"},
                    revision="FAKE",
                ),
            )
            cohort = root / "data/sources/fakeddit_v3/balanced500_ctx77_v32"
            cohort.mkdir(parents=True)
            write_json(cohort / "manifest.json", dict(cohort_fingerprint="FAKE"))
            tools = root / "tools"
            tools.mkdir()
            shutil.copy2(REPO / "tools/kaggle_kernel.py", tools / "kaggle_kernel.py")
            wheel = root / "fakeddit_v3-3.0.0.dev1-py3-none-any.whl"
            wheel.write_bytes(b"FAKE PACKAGE FOR PREPARATION TEST ONLY")
            prepare.__globals__["__file__"] = str(tools / "prepare_kaggle.py")
            identifier = prepare(wheel, root / "out", owner="test-owner", revision="v2")
            verify_files(root / "out")
            self.assertTrue(identifier.startswith("test-owner/"))
            self.assertFalse(read_json(root / "out/preparation.json")["job_started"])
            self.assertFalse(read_json(root / "out/plan/plan.json")["data_accessed"])
            self.assertEqual(read_json(root / "out/code/zeroshot.json")["version"], "fakeddit-zs-v2")
            self.assertEqual(
                read_json(root / "out/code/zeroshot_bank.json")["version"], "fakeddit-zs-descriptors-v2"
            )
            for regime in ["zero_shot", "both"]:
                folder = root / "out" / ("kernel_" + regime)
                meta = read_json(folder / "kernel-metadata.json")
                self.assertTrue(meta["is_private"])
                self.assertEqual(len(meta["dataset_sources"]), 2)
                compile((folder / "kernel.py").read_text(), "kernel.py", "exec")
            with self.assertRaises(FileExistsError):
                prepare(wheel, root / "out", revision="v2")
            from fakeddit_v3.common import file_hash, seal_files

            quality = root / "quality"
            quality.mkdir()
            write_json(quality / "validate_roles.json", {str(i): "dev_model" for i in range(1497)})
            identity = read_json(configs / "zeroshot_quality_v33.json")["cohort_fingerprint"]
            write_json(
                quality / "manifest.json",
                dict(
                    cohort_fingerprint=identity,
                    validate_roles=dict(
                        file="validate_roles.json", sha256=file_hash(quality / "validate_roles.json")
                    ),
                ),
            )
            seal_files(quality)
            archive = root / "quality.zip"
            with zipfile.ZipFile(archive, "x") as zipped:
                for path in quality.iterdir():
                    zipped.write(path, path.name)
            prepare(
                wheel,
                root / "quality_out",
                owner="test-owner",
                cohort_path=quality,
                dataset_zip=archive,
                data_id="test-owner/quality",
            )
            job = read_json(root / "quality_out/code/job.json")
            self.assertEqual(job["query_samples"], 1497)
            self.assertEqual(job["dataset_zip_name"], "quality.zip")
            self.assertEqual(job["cohort_fingerprint"], identity)
            self.assertEqual(read_json(root / "quality_out/plan/plan.json")["expected_query_count"], 1497)
            verify_files(root / "quality_out")
            self.assertEqual(read_json(root / "quality_out/code/zeroshot.json")["version"], "fakeddit-zs-v3")
            self.assertEqual(len(read_json(root / "quality_out/code/zeroshot.json")["methods"]), 20)
            with self.assertRaisesRegex(ValueError, "v3 requires explicit"):
                prepare(wheel, root / "missing_cohort")
            with self.assertRaises(ValueError):
                prepare(wheel, root / "bad_quality", cohort_path=quality)
            with zipfile.ZipFile(archive, "a") as zipped:
                zipped.writestr("test/samples.jsonl", "not allowed")
            with self.assertRaisesRegex(ValueError, "Unsafe/test"):
                prepare(
                    wheel,
                    root / "bad_archive",
                    cohort_path=quality,
                    dataset_zip=archive,
                    data_id="test-owner/quality",
                )

    def test_collection_verifies_all_before_moving_and_never_overwrites(self):
        from fakeddit_v3.common import seal_files

        collect = runpy.run_path(str(REPO / "tools/collect_kaggle.py"))["collect"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "download"
            folder = source / "results/zero_shot/image/dev_n1500/test1"
            folder.mkdir(parents=True)
            write_json(folder / "summary.json", dict(synthetic=True))
            seal_files(folder)
            target = root / "project"
            self.assertEqual(collect(source, target), 1)
            self.assertTrue((target / "results/zero_shot/image/dev_n1500/test1/summary.json").exists())
            folder.mkdir(parents=True)
            write_json(folder / "summary.json", dict(synthetic=True))
            seal_files(folder)
            with self.assertRaises(FileExistsError):
                collect(source, target)
            self.assertTrue(folder.exists())
            (folder / "summary.json").write_text("tampered")
            with self.assertRaises(ValueError):
                collect(source, root / "other")
