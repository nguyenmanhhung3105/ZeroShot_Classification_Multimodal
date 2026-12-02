import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from fakeddit_v3.calibration import calibrate, select_threshold
from fakeddit_v3.common import SEEDS, VERSION, read_json, verify_files
from fakeddit_v3.demo import InferenceService, make_server, replay
from fakeddit_v3.encoding import MetaCLIPEncoder, unit
from fakeddit_v3.evaluation import run_grid
from fakeddit_v3.output import prediction_record, transfer_report
from fakeddit_v3.protocol import prepare, verify_lock
from fakeddit_v3.smoke import smoke
from fakeddit_v3.workflow import feature_block


class WorkflowTests(unittest.TestCase):
    def test_end_to_end_smoke_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "smoke"
            result = smoke(out)
            self.assertEqual(result["execution_mode"], "synthetic_demo")
            verify_files(out)
            verify_lock(read_json(out / "protocol.json"))
            report = read_json(out / "evaluation/comparison.json")
            self.assertEqual(len(report["methods"]), 7)
            for trial in report["methods"].values():
                self.assertEqual([r["seed"] for r in trial["runs"]], SEEDS)
            block = feature_block(out / "dataset", out / "dev_cache", "dev", role="dev_model")
            self.assertEqual(len(block["ids"]), 60)
            self.assertFalse(read_json(out / "NOTICE.json")["scientific_results"])
            replayed = replay(read_json(out / "result.json"))
            self.assertEqual(replayed["metadata"]["source_execution_mode"], "synthetic_demo")

    def test_prepare_does_not_read_runtime_or_data(self):
        with tempfile.TemporaryDirectory() as d:
            with patch("fakeddit_v3.encoding.MetaCLIPEncoder", side_effect=AssertionError("must not load")):
                p = prepare(
                    dict(version=VERSION, dataset="/dataraw/not-readable", test="/test/no-read"),
                    Path(d) / "plan",
                )
            self.assertFalse(p["test_access"])
            self.assertFalse(p["weights_loaded"])

    def test_calibration_roles_and_group_leakage(self):
        def block(role, start):
            return dict(
                role=role,
                split="dev",
                ids=[str(i) for i in range(start, start + 6)],
                group_ids=[str(i) for i in range(start, start + 6)],
                logits=np.eye(6) * 2,
                labels=np.arange(6),
            )

        fit = block("cal_fit", 0)
        held = block("cal_eval", 6)
        review = block("dev_review", 12)
        with tempfile.TemporaryDirectory() as d:
            calibrate(fit, held, review, Path(d) / "calibration")
            self.assertTrue((Path(d) / "calibration/after.svg").exists())
            held["group_ids"] = fit["group_ids"]
            with self.assertRaises(ValueError):
                calibrate(fit, held, review, Path(d) / "bad")
        threshold = select_threshold(np.eye(6) * 3, np.arange(6)[::-1])
        self.assertTrue(threshold["review_all"])

    def test_evaluation_rejects_test_before_fitting(self):
        with self.assertRaises(ValueError):
            run_grid(dict(split="test"), {}, {}, "never_created")

    def test_live_lock_fails_before_loading_weights(self):
        with self.assertRaises(ValueError):
            MetaCLIPEncoder({})

    def test_invalid_encoder_vectors(self):
        for value in [np.zeros((1, 4)), [[float("nan"), 1]], np.ones(4)]:
            with self.assertRaises(ValueError):
                unit(value)

    def test_multilingual_groups_and_language_review(self):
        r = prediction_record(
            np.array([10, 0, 0, 0, 0, 0]),
            language="vi",
            temperature=1,
            threshold=0.1,
            calibrated_languages=["en"],
        )
        self.assertEqual(r["prediction_status"], "review_required")
        self.assertIn("LANGUAGE_CALIBRATION_UNVALIDATED", r["prediction_reason_codes"])
        rows = [
            dict(
                language=language,
                source_group_id="g",
                split="dev",
                role="dev_model",
                label=0,
                prediction=0,
                reviewer="human",
                translation_version="v1",
            )
            for language in ["en", "vi"]
        ]
        self.assertEqual(set(transfer_report(rows)["languages"]), {"en", "vi"})
        rows[1]["split"] = "test"
        with self.assertRaises(ValueError):
            transfer_report(rows)

    def test_demo_input_validation(self):
        service = InferenceService(synthetic=True)
        self.assertEqual(service.infer(dict(title=""))["prediction_status"], "invalid_input")
        self.assertEqual(
            service.infer(dict(title="a valid title", image="!!"))["prediction_reason_codes"],
            ["INVALID_IMAGE"],
        )
        with self.assertRaises(ValueError):
            InferenceService().infer({})

    def test_http_replay_without_loading_model(self):
        server = make_server(InferenceService(), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}"
        try:
            self.assertIn("replay_only", urlopen(root + "/status").read().decode())
            self.assertIn("Image & Title Lab", urlopen(root).read().decode())
            record = prediction_record(np.arange(6), language="en", execution_mode="synthetic_demo")
            request = Request(
                root + "/replay", json.dumps(record).encode(), headers={"Content-Type": "application/json"}
            )
            saved = json.loads(urlopen(request).read())
            self.assertEqual(saved["execution_mode"], "saved_result")
            request = Request(root + "/infer", b"{}", headers={"Origin": "https://evil.example"})
            with self.assertRaises(HTTPError) as e:
                urlopen(request)
            self.assertEqual(e.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
