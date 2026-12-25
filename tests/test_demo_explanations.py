"""Real explanation path with tiny deterministic predictors, never a downloaded model."""

import base64
import io
import json
import re
import unittest

import numpy as np
from PIL import Image

from fakeddit_v3.demo import InferenceService
from fakeddit_v3.demo_inference import Engine
from fakeddit_v3.demo_service import MAX_BODY, Store, validate_request


class FixtureEncoder:
    metadata = {"notice": "TEST FIXTURE, not GPU evidence"}

    def encode_images(self, images):
        return np.array([[np.asarray(image).mean() / 255] for image in images])

    def encode_texts(self, titles):
        return np.array([[float("Paris" in title)] for title in titles])


class FixtureHead:
    demo_modality = "image_title"

    def __init__(self):
        self.calls = 0

    def predict(self, v, t, task="6way"):
        self.calls += 1
        logits = np.full((1, 2 if task == "2way" else 6), 0.1)
        logits[0, 0] = 2 + v[0, 0] + t[0, 0]
        branches = np.stack([logits, logits, np.zeros_like(logits)], axis=1)
        return dict(logits=logits, alpha=np.array([[0.75, 0.25, 0]]), branches=branches)


def service():
    result = InferenceService()
    result.encoder, result.head, result.zero = FixtureEncoder(), FixtureHead(), True
    result.mode = "live_inference"
    result.metadata = {"notice": "UNIT TEST predictor, not a live Kaggle model"}
    return result


def payload(task="2way", explain=True):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "red").save(buffer, format="PNG")
    title = "  Paris café 🙂 has rain today  "
    return dict(
        image=base64.b64encode(buffer.getvalue()).decode(),
        title=title,
        task=task,
        pipeline="single",
        backbones=["metaclip2"],
        methods=["clip_image_title"],
        explain=explain,
        language="en",
        spans=[[2, 7], [8, 12]],
    )


class DemoExplanationTests(unittest.TestCase):
    def test_worker_passes_120_second_budget_and_service_caps_at_120(self):
        from unittest.mock import patch

        native = service()

        def unavailable(*args, **kwargs):
            return dict(
                method="joint_integrated_gradients_v1",
                evidence_status="insufficient",
                evidence_reason_codes=["ATTRIBUTION_SCORER_UNSUPPORTED"],
                target=0,
            )

        with patch("fakeddit_v3.demo.explain_occlusion", side_effect=unavailable) as explain:
            result = Engine(native).run(validate_request(payload()), lambda event: None)
            self.assertEqual(result["rows"][0]["status"], "complete")
            self.assertEqual(explain.call_args.kwargs["seconds"], 120.0)
            detailed = payload()
            detailed.update(occlusion_grid=8, text_group_size=2)
            Engine(native).run(validate_request(detailed), lambda event: None)
            self.assertEqual(explain.call_args.kwargs["grid"], 8)
            self.assertEqual(explain.call_args.kwargs["group_size"], 2)
            request = validate_request(payload())
            for budget in [120.0, 999.0]:
                request["explanation_seconds"] = budget
                native.infer(request)
                self.assertEqual(explain.call_args.kwargs["seconds"], 120.0)

    def test_request_queue_preserves_original_unicode_offsets(self):
        request = validate_request(payload())
        self.assertEqual(request["title"], payload()["title"])
        self.assertEqual(request["title"][8:12], "café")
        store = Store()
        store.submit(request)
        claimed = store.claim("test")
        self.assertEqual(claimed["payload"]["spans"], [[2, 7], [8, 12]])
        self.assertTrue(claimed["payload"]["explain"])

    def test_invalid_flags_spans_and_language_are_rejected(self):
        for fields in [
            dict(explain="true"),
            dict(language=[]),
            dict(language="xx"),
            dict(spans=[[True, 3]]),
            dict(spans=[[0, 999]]),
            dict(spans=[[0, 0]]),
            dict(spans=[[2, 7], [4, 8]]),
            dict(spans=[[0, 1]] * 9),
            dict(protected_spans=[[2, 7]]),
        ]:
            request = payload()
            request.update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                validate_request(request)

    def test_both_tasks_return_actual_occlusion_regions_and_unicode_words(self):
        for task in ["2way", "6way"]:
            native = service()
            result = Engine(native).run(validate_request(payload(task)), lambda event: None)
            row = result["rows"][0]
            self.assertEqual(row["status"], "complete")
            record = row["record"]
            evidence = record["evidence"]
            self.assertEqual(evidence["method"], "occlusion_deletion_v1")
            self.assertTrue(evidence["complete"])
            self.assertEqual(sum(r["kind"] == "image" for r in evidence["interventions"]), 36)
            self.assertEqual(
                [r["text"] for r in evidence["interventions"] if r["kind"] == "text"], ["Paris", "café"]
            )
            self.assertEqual(native.head.calls, evidence["evaluations"])
            self.assertLess(len(json.dumps(result).encode()), MAX_BODY)

    def test_disabled_analysis_is_one_prediction_without_display_payload(self):
        native = service()
        result = Engine(native).run(validate_request(payload(explain=False)), lambda event: None)
        record = result["rows"][0]["record"]
        self.assertEqual(native.head.calls, 1)
        self.assertEqual(record["evidence_status"], "not_computed")
        self.assertNotIn("display_image", record["metadata"])

    def test_explicit_spans_are_measured_without_exceeding_limit(self):
        request = payload()
        request["title"] = "Paris café one two three four five six seven"
        request["spans"] = [[w.start(), w.end()] for w in list(re.finditer(r"\S+", request["title"]))[:8]]
        native = service()
        record = Engine(native).run(validate_request(request), lambda event: None)["rows"][0]["record"]
        self.assertEqual(sum(r["kind"] == "text" for r in record["evidence"]["interventions"]), 8)
        self.assertEqual(native.head.calls, record["evidence"]["evaluations"])

    def test_multi_method_request_returns_explanations_for_each_head(self):
        few = service()
        few.zero = False
        request = payload("6way")
        request["methods"].append("fewshot_flat")
        rows = Engine(service(), few).run(validate_request(request), lambda event: None)["rows"]
        self.assertEqual([row["method"] for row in rows], ["clip_image_title", "fewshot_flat"])
        for row in rows:
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["record"]["evidence"]["method"], "occlusion_deletion_v1")

    def test_bounded_display_preserves_upright_coordinate_geometry(self):
        buffer = io.BytesIO()
        image = Image.new("RGB", (1300, 700), "red")
        exif = Image.Exif()
        exif[274] = 6
        image.save(buffer, format="JPEG", exif=exif)
        request = payload()
        request["image"] = base64.b64encode(buffer.getvalue()).decode()
        record = Engine(service()).run(validate_request(request), lambda event: None)["rows"][0]["record"]
        self.assertEqual(record["metadata"]["image_size"], [700, 1300])
        self.assertLessEqual(max(record["metadata"]["display_image_size"]), 1024)
        self.assertTrue(record["evidence"]["complete"])
        for r in record["evidence"]["interventions"]:
            if r["kind"] == "image":
                self.assertLessEqual(r["x2"], 700)
                self.assertLessEqual(r["y2"], 1300)


if __name__ == "__main__":
    unittest.main()
