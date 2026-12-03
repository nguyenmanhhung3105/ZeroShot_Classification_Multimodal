"""Capture planning/guards only; no browser, worker calls, tokens or GPU jobs."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from tools.capture_live_demo import (
    capture,
    capture_case,
    cases_from,
    label_coverage,
    origin,
    require_live_job,
    reviewed_spans,
    utf16_offset,
    wait_job,
)


class CaptureLiveDemoTests(unittest.TestCase):
    def test_model_capture_is_cropped_and_demo_capture_is_full_web_page(self):
        page = Mock()
        capture(page, "#sim-visual", Path("model.png"))
        page.locator.assert_called_with("#sim-visual")
        page.locator.return_value.screenshot.assert_called_once()
        page.screenshot.assert_not_called()
        capture(page, None, Path("demo.png"))
        page.locator.assert_called_with("body")
        page.screenshot.assert_called_once_with(
            path="demo.png", full_page=True, animations="disabled", timeout=30000
        )

    def test_missing_predicted_labels_are_reported_without_relabeling_cases(self):
        cases = [
            dict(task="2way", reference="Real"),
            dict(task="2way", reference="Fake"),
            dict(task="6way", reference="True"),
        ]
        results = [
            dict(task="2way", outcomes=[dict(method="clip_image_title", predicted="Fake")]),
            dict(task="2way", outcomes=[dict(method="clip_image_title", predicted="Fake")]),
            dict(task="6way", outcomes=[dict(method="clip_image_title", predicted="Real")]),
        ]
        summary = label_coverage(cases, results)
        self.assertEqual(summary["2way/clip_image_title"]["predicted_labels"], ["Fake"])
        self.assertEqual(summary["2way/clip_image_title"]["missing_predicted_labels"], ["Real"])
        self.assertEqual(summary["6way/clip_image_title"]["missing_predicted_labels"], [])
        self.assertEqual(cases[0]["reference"], "Real")

    def test_report_mode_captures_one_figure_per_sample_method_and_details_are_optional(self):
        case = dict(task="2way", id="58wpoj", title="inmates escape", reference="Real", spans=[[0, 7]])
        record = dict(
            execution_mode="live_inference",
            predicted_name="Fake",
            evidence_status="insufficient",
            metadata={"encoder": {"execution_mode": "live_inference"}},
            evidence={
                "interventions": [
                    {"kind": "image", "delta": 0.2},
                    {"kind": "text", "delta": 0.1, "start": 0},
                ]
            },
        )
        job = dict(
            id="fixture",
            status="complete",
            rows=[dict(method="clip_image_title", status="complete", record=record)],
        )
        for details, expected, reference, prediction, matches, only_correct in [
            (False, 1, "Real", "Fake", False, False),
            (True, 5, "Real", "Fake", False, False),
            (False, 1, "Real", "True", True, False),
            (False, 1, "Manipulated", "Manipulated Content", True, False),
            (False, 0, "Real", "Fake", False, True),
            (False, 1, "Real", "True", True, True),
        ]:
            case["reference"] = reference
            record["predicted_name"] = prediction
            page = MagicMock()
            page.locator.return_value.input_value.return_value = case["title"]
            response = Mock(ok=True)
            response.json.return_value = {"id": "fixture"}
            page.expect_response.return_value.__enter__.return_value = SimpleNamespace(value=response)
            with (
                self.subTest(details=details, prediction=prediction),
                tempfile.TemporaryDirectory() as directory,
                patch("tools.capture_live_demo.wait_worker", return_value={"methods": ["clip_image_title"]}),
                patch("tools.capture_live_demo.wait_job", return_value=job),
                patch("tools.capture_live_demo.capture") as shot,
            ):
                result = capture_case(
                    page,
                    "http://127.0.0.1:8765",
                    case,
                    Path(directory),
                    600,
                    details=details,
                    only_correct=only_correct,
                )
                self.assertEqual(shot.call_count, expected)
                if not details and expected:
                    self.assertIsNone(shot.call_args.args[1])
                self.assertEqual(result["outcomes"][0]["matches_reference"], matches)
                self.assertEqual(result["outcomes"][0]["predicted"], prediction)
                page.expect_response.assert_called_once()

    def test_waits_for_entire_job_even_when_some_rows_are_already_complete(self):
        page = Mock()
        updates = [
            {"id": "example", "status": "queued"},
            {"id": "example", "status": "running", "rows": [{"status": "complete"}]},
            {"id": "example", "status": "complete"},
        ]
        with patch("tools.capture_live_demo.get_json", side_effect=updates) as get:
            result = wait_job(page, "http://127.0.0.1:8765", {"id": "example"}, 600)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(page.wait_for_timeout.call_count, 2)
        page.request.post.assert_not_called()

    def test_wait_timeout_preserves_running_job_without_resubmitting(self):
        page = Mock()
        pending = {"id": "slow", "status": "running"}
        with (
            patch("tools.capture_live_demo.time.monotonic", side_effect=[0, 0, 601]),
            patch("tools.capture_live_demo.get_json", return_value=pending),
        ):
            result = wait_job(page, "http://127.0.0.1:8765", {"id": "slow"}, 600)
        self.assertEqual(result, pending)
        page.request.post.assert_not_called()

    def test_only_credential_free_local_origins(self):
        self.assertEqual(origin("http://127.0.0.1:8765/"), "http://127.0.0.1:8765")
        self.assertEqual(origin("http://localhost:8765"), "http://localhost:8765")
        for url in [
            "https://example.com",
            "http://user:secret@localhost:8765",
            "http://localhost:8765/?token=x",
            "http://localhost:8765/path",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                origin(url)

    def test_all_eight_public_demo_titles_have_nonoverlapping_reviewed_phrases(self):
        file = Path(__file__).resolve().parents[1] / "src/fakeddit_v3/web/demo-cases.json"
        cases = cases_from(json.loads(file.read_text()))
        self.assertEqual(len(cases), 8)
        self.assertEqual([case["task"] for case in cases], ["2way"] * 2 + ["6way"] * 6)
        self.assertTrue(all(2 <= len(case["spans"]) <= 8 for case in cases))
        altered = {"binary_samples": [], "samples": []}
        with self.assertRaises(ValueError):
            cases_from(altered)

    def test_unicode_offsets_and_changed_titles(self):
        title = "🙂 Paris café today"
        self.assertEqual(reviewed_spans(title, ["Paris", "café"]), [[2, 7], [8, 12]])
        self.assertEqual(utf16_offset(title, 2), 3)
        for title, phrases in [
            ("a bird and a bird", ["a bird"]),
            ("a bird", ["changed"]),
            ("a bird", ["a bird", "bird"]),
        ]:
            with self.subTest(title=title), self.assertRaises(ValueError):
                reviewed_spans(title, phrases)

    def test_report_guard_rejects_replay_synthetic_missing_measurements_and_partial_jobs(self):
        job = {
            "status": "complete",
            "rows": [
                {
                    "status": "complete",
                    "record": {
                        "execution_mode": "live_inference",
                        "predicted_name": "Real",
                        "evidence_status": "insufficient",
                        "metadata": {"encoder": {"execution_mode": "live_inference"}},
                        "evidence": {"interventions": [{"kind": "image", "delta": 0.0}]},
                    },
                }
            ],
        }
        self.assertEqual(len(require_live_job(job)), 1)
        for mode in ["synthetic_demo", "saved_result", "saved_examples"]:
            bad = copy.deepcopy(job)
            bad["rows"][0]["record"]["execution_mode"] = mode
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                require_live_job(bad)
        for kind in ["encoder", "measurements", "status"]:
            bad = copy.deepcopy(job)
            if kind == "encoder":
                bad["rows"][0]["record"]["metadata"]["encoder"]["execution_mode"] = "synthetic_demo"
            elif kind == "measurements":
                bad["rows"][0]["record"]["evidence"]["interventions"] = []
            else:
                bad["status"] = "running"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                require_live_job(bad)


if __name__ == "__main__":
    unittest.main()
