"""Bounded candidate planning and success checks; no model/worker calls."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.capture_live_candidates import collect, load_candidates, pending_methods, remaining_targets


class LiveCandidateTests(unittest.TestCase):
    def test_resume_keeps_successes_and_does_not_rerun_previously_tried_inputs(self):
        caps = {"methods": ["clip_image_title"]}
        cases = [
            dict(task="2way", id="done", reference="Real"),
            dict(task="2way", id="tried", reference="Fake"),
            dict(task="2way", id="new", reference="Fake"),
        ]

        def result(case, matched):
            return dict(
                **case,
                status="captured",
                outcomes=[
                    dict(
                        method="clip_image_title",
                        reference=case["reference"],
                        predicted=case["reference"] if matched else "Real",
                        matches_reference=matched,
                        screenshot_saved=matched,
                    )
                ],
            )

        old = [result(cases[0], True), result(cases[1], False)]
        manifest = {"cases": old.copy(), "pipelines": ["existing-model.png"]}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "tools.capture_live_candidates.capture.capture_case", return_value=result(cases[2], True)
            ) as run,
        ):
            missing = collect(
                Mock(), "http://127.0.0.1:8765", cases, caps, Path(directory), manifest, 1200, 5
            )
        self.assertEqual(missing, [])
        run.assert_called_once()
        self.assertEqual(run.call_args.args[2]["id"], "new")
        self.assertEqual(manifest["cases"][:2], old)
        self.assertEqual(manifest["pipelines"], ["existing-model.png"])

    def test_sequential_run_skips_backups_after_success_and_stops_when_covered(self):
        cases = [
            dict(task="2way", reference="Real", id="wrong"),
            dict(task="2way", reference="Real", id="right"),
            dict(task="2way", reference="Real", id="backup"),
            dict(task="2way", reference="Fake", id="fake"),
        ]
        caps = {"methods": ["clip_image_title"]}

        def outcome(case, predicted, matched):
            return dict(
                **case,
                status="captured",
                outcomes=[
                    dict(
                        method="clip_image_title",
                        reference=case["reference"],
                        predicted=predicted,
                        matches_reference=matched,
                        screenshot_saved=matched,
                    )
                ],
            )

        responses = [
            outcome(cases[0], "Fake", False),
            outcome(cases[1], "Real", True),
            outcome(cases[3], "Fake", True),
        ]
        page = Mock()
        manifest = {"cases": []}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tools.capture_live_candidates.capture.capture_case", side_effect=responses) as run,
        ):
            missing = collect(page, "http://127.0.0.1:8765", cases, caps, Path(directory), manifest, 1200, 20)
        self.assertEqual(missing, [])
        self.assertEqual([call.args[2]["id"] for call in run.call_args_list], ["wrong", "right", "fake"])
        self.assertTrue(all(call.kwargs["only_correct"] for call in run.call_args_list))
        self.assertEqual(page.wait_for_timeout.call_count, 2)
        self.assertEqual(len(manifest["cases"]), 3)

    def test_a_wrong_prediction_does_not_cover_the_reference_class(self):
        case = dict(task="6way", reference="False Connection")
        caps = {"methods": ["clip_image_title", "fewshot_flat"]}
        results = [
            dict(
                task="6way",
                outcomes=[
                    dict(
                        method="clip_image_title",
                        reference="False Connection",
                        predicted="True",
                        matches_reference=False,
                        screenshot_saved=False,
                    )
                ],
            )
        ]
        self.assertEqual(pending_methods(case, caps, results), ["clip_image_title", "fewshot_flat"])
        results.append(
            dict(
                task="6way",
                outcomes=[
                    dict(
                        method="fewshot_flat",
                        reference="False Connection",
                        predicted="False Connection",
                        matches_reference=True,
                        screenshot_saved=True,
                    )
                ],
            )
        )
        self.assertEqual(pending_methods(case, caps, results), ["clip_image_title"])
        self.assertEqual(len(remaining_targets([case], caps, results)), 1)

    def test_binary_does_not_request_unsupported_few_shot_and_aliases_match(self):
        case = dict(task="2way", reference="Real")
        caps = {"methods": ["clip_image_title", "fewshot_flat"]}
        self.assertEqual(pending_methods(case, caps, []), ["clip_image_title"])
        results = [
            dict(
                task="2way",
                outcomes=[
                    dict(
                        method="clip_image_title",
                        reference="Real",
                        predicted="True",
                        matches_reference=True,
                        screenshot_saved=True,
                    )
                ],
            )
        ]
        self.assertEqual(pending_methods(case, caps, results), [])

    def test_candidates_are_bounded_to_verified_input_files_and_reviewed_phrases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            image = root / "images/input.jpg"
            image.write_bytes(b"fixture image bytes")
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            candidates = []
            for task, labels in [
                ("2way", ["Real", "Fake"]),
                (
                    "6way",
                    [
                        "True",
                        "Satire/Parody",
                        "False Connection",
                        "Imposter Content",
                        "Manipulated Content",
                        "Misleading Content",
                    ],
                ),
            ]:
                for i, label in enumerate(labels):
                    candidates.append(
                        dict(
                            id=f"case_{i}",
                            task=task,
                            label=label,
                            title="reviewed whole phrase",
                            phrases=["whole phrase"],
                            image="images/input.jpg",
                            image_sha256=digest,
                        )
                    )
            path = root / "candidates.json"
            data = dict(mode="live_candidates", candidates=candidates)
            path.write_text(json.dumps(data))
            loaded = load_candidates(path)
            self.assertEqual(len(loaded), 8)
            self.assertTrue(all(row["spans"] == [[9, 21]] for row in loaded))
            candidates[0]["image"] = "../outside.jpg"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_candidates(path)
            candidates[0]["image"] = "images/input.jpg"
            image.write_bytes(b"modified")
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_candidates(path)


if __name__ == "__main__":
    unittest.main()
