"""Submission guards for the final runner; no network or data inference."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class FinalRunnerTests(unittest.TestCase):
    def test_new_run_rejects_queued_previous_job(self):
        m = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            receipt = p / "launch.json"
            receipt.write_text(json.dumps({"kernel_reference": "owner/job/1"}))
            with (
                patch.object(m, "receipt", receipt),
                patch.object(m, "call", side_effect=["quota", "queued"]),
            ):
                with self.assertRaisesRegex(RuntimeError, "has not stopped"):
                    m.main(new_run=True)
            self.assertTrue(receipt.exists())

    def test_status403_uses_verified_file_listing(self):
        m = self.load()
        with patch.object(
            m,
            "call",
            side_effect=[
                RuntimeError("403 Forbidden"),
                json.dumps({"datasetFiles": [{"name": "final9000_payload.zip"}]}),
            ],
        ) as call:
            self.assertTrue(m.dataset_ready("owner/data"))
            self.assertEqual(call.call_args.args[0][:2], ["datasets", "files"])

    def test_status403_cannot_bypass_missing_payload_or_authentication(self):
        m = self.load()
        for response in [json.dumps({"datasetFiles": []}), RuntimeError("403 Forbidden")]:
            with patch.object(m, "call", side_effect=[RuntimeError("403 Forbidden"), response]):
                with self.assertRaises(RuntimeError):
                    m.dataset_ready("owner/data")

    def test_processing_status_waits(self):
        m = self.load()
        with patch.object(m, "call", return_value=json.dumps({"status": "processing"})):
            self.assertFalse(m.dataset_ready("owner/data"))

    def load(self):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        spec = importlib.util.spec_from_file_location(
            "final_runner", Path(__file__).resolve().parents[1] / "tools/run_final_kaggle.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def setup_bundle(self, p):
        (p / "kernel").mkdir()
        (p / "preparation.json").write_text(json.dumps({"payload_sha256": "abc", "dataset_id": "owner/data"}))
        (p / "kernel/kernel-metadata.json").write_text(json.dumps({"id": "owner/job"}))

    def test_quota_failure_prevents_any_upload_or_submission(self):
        m = self.load()
        with patch.object(m, "call", side_effect=RuntimeError("auth")) as call:
            with self.assertRaisesRegex(RuntimeError, "auth"):
                m.main()
            self.assertEqual(call.call_args.args[0], ["quota"])
            self.assertEqual(call.call_count, 1)

    def test_completed_receipt_never_resubmits(self):
        m = self.load()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.setup_bundle(p)
            receipt = p / "launch.json"
            receipt.write_text(
                json.dumps({"payload_sha256": "abc", "status": "collected", "download": "saved"})
            )
            with (
                patch.object(m, "bundle", p),
                patch.object(m, "receipt", receipt),
                patch.object(m, "call", return_value="quota") as call,
            ):
                m.main()
                self.assertEqual(call.call_count, 1)

    def test_unconfirmed_submission_and_changed_payload_are_blocked(self):
        m = self.load()
        for state, error in [
            ({"payload_sha256": "abc", "status": "submitting"}, RuntimeError),
            ({"payload_sha256": "changed", "status": "collected"}, AssertionError),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                self.setup_bundle(p)
                receipt = p / "launch.json"
                receipt.write_text(json.dumps(state))
                with (
                    patch.object(m, "bundle", p),
                    patch.object(m, "receipt", receipt),
                    patch.object(m, "call", return_value="quota") as call,
                ):
                    with self.assertRaises(error):
                        m.main()
                    self.assertEqual(call.call_count, 1)
