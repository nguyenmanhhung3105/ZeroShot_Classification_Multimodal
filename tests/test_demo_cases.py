"""Saved real predictions must never masquerade as fresh model inference."""

import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fakeddit_v3.common import read_json
from fakeddit_v3.demo import InferenceService, make_server

CASES = Path(__file__).resolve().parents[1] / "src/fakeddit_v3/web/demo-cases.json"


class DemoCasesTests(unittest.TestCase):
    def test_current_ui_api_runs_both_tasks_as_explicit_replay(self):
        service = InferenceService(demo_cases=CASES)
        with patch("fakeddit_v3.demo.ThreadingHTTPServer") as factory:
            make_server(service, port=8765)
            handler_type = factory.call_args.args[1]

        def request(path, payload=None):
            handler = handler_type.__new__(handler_type)
            handler.server = SimpleNamespace(server_port=8765)
            handler.path = path
            raw = json.dumps(payload).encode() if payload is not None else b""
            handler.headers = {"Host": "127.0.0.1:8765", "Content-Length": str(len(raw))}
            handler.rfile = io.BytesIO(raw)
            result = []
            handler.send = lambda status, body, *args: result.append((status, json.loads(body)))
            (handler.do_POST if payload is not None else handler.do_GET)()
            return result[0]

        status, catalog = request("/api/catalog")
        self.assertEqual(status, 200)
        self.assertEqual(catalog["tasks"], ["2way", "6way"])
        cases = read_json(CASES)
        for sample in [cases["binary_samples"][0], cases["samples"][3]]:
            task = sample["record"]["task"]
            status, job = request("/api/jobs", dict(
                image=sample["image_base64"], title=sample["title"], task=task,
                pipeline="single", backbones=["metaclip2"], methods=["recorded_result"],
            ))
            self.assertEqual(status, 200)
            self.assertEqual(job["task"], task)
            self.assertEqual(job["record"]["execution_mode"], "saved_result")
            self.assertEqual(job["rows"][0]["predicted"], sample["record"]["predicted_name"])
            self.assertEqual(request("/api/jobs/" + job["id"])[1], job)
        self.assertEqual(len(request("/api/jobs")[1]), 2)

    def test_two_binary_and_six_class_examples_use_native_records(self):
        data = read_json(CASES)
        self.assertEqual(len(data["samples"]), 6)
        self.assertEqual(len(data["binary_samples"]), 2)
        self.assertEqual({s["record"]["metadata"]["ground_truth"] for s in data["samples"]}, set(range(6)))
        self.assertEqual(
            {s["record"]["metadata"]["ground_truth"] for s in data["binary_samples"]}, {0, 1}
        )
        self.assertNotIn("csz019q", {s["id"] for s in data["samples"] + data["binary_samples"]})

    def test_all_examples_replay_their_own_task_without_loading_a_model(self):
        service = InferenceService(demo_cases=CASES)
        data = read_json(CASES)
        for sample in data["samples"] + data["binary_samples"]:
            task = sample["record"]["task"]
            result = service.infer(dict(image=sample["image_base64"], title=sample["title"], task=task))
            self.assertEqual(result["predicted_label"], result["metadata"]["ground_truth"])
            self.assertEqual(result["task"], task)
            self.assertEqual(len(result["raw_logits"]), 2 if task == "2way" else 6)
            self.assertIn(f"zero_shot_{task}", result["method_version"])
            self.assertEqual(result["execution_mode"], "saved_result")
            self.assertEqual(result["metadata"]["source_execution_mode"], "live_inference")
        self.assertIsNone(service.encoder)

    def test_binary_records_are_not_derived_from_six_way_predictions(self):
        data = read_json(CASES)
        for sample in data["binary_samples"]:
            self.assertEqual(sample["record"]["task"], "2way")
            self.assertIn("zero_shot_2way_11", sample["record"]["metadata"]["source_array"])

    def test_changed_input_and_new_explanation_are_rejected(self):
        service = InferenceService(demo_cases=CASES)
        sample = read_json(CASES)["samples"][0]
        for override in [
            dict(title=sample["title"] + " changed"),
            dict(task="3way"),
            dict(explain=True),
            dict(image=""),
        ]:
            payload = dict(image=sample["image_base64"], title=sample["title"], task="6way")
            payload.update(override)
            with self.assertRaises(ValueError):
                service.infer(payload)
