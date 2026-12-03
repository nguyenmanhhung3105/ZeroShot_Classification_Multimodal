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

    def test_both_tasks_return_measured_regions_and_reviewed_words(self):
        for task in ["2way", "6way"]:
            native = service()
            events = []
            result = Engine(native).run(validate_request(payload(task)), events.append)
            row = result["rows"][0]
            self.assertEqual(row["status"], "complete")
            record, evidence = row["record"], row["record"]["evidence"]
            observed = [item for item in evidence["interventions"] if not item["control"]]
            self.assertEqual(len([item for item in observed if item["kind"] == "image"]), 16)
            self.assertEqual([item["text"] for item in observed if item["kind"] == "text"], ["Paris", "café"])
            self.assertEqual(record["evidence_status"], "insufficient")
            self.assertIn("EXPLANATION_RULES_NOT_VALIDATED", record["evidence_reason_codes"])
            self.assertEqual(evidence["selected_pairs"], [])
            self.assertEqual(evidence["evaluations"], native.head.calls - 1)
            self.assertTrue(record["metadata"]["display_image"].startswith("data:image/png;base64,"))
            self.assertLess(len(json.dumps(result).encode()), MAX_BODY)
            self.assertEqual(native.head.demo_modality, "image_title")
            self.assertTrue(any("đo vùng" in event.get("message", "") for event in events))

    def test_disabled_analysis_is_one_prediction_without_display_payload(self):
        native = service()
        result = Engine(native).run(validate_request(payload(explain=False)), lambda event: None)
        record = result["rows"][0]["record"]
        self.assertEqual(native.head.calls, 1)
        self.assertEqual(record["evidence_status"], "not_computed")
        self.assertNotIn("display_image", record["metadata"])

    def test_eight_spans_leave_budget_for_all_sixteen_image_regions(self):
        request = payload()
        request["title"] = "Paris café one two three four five six seven"
        request["spans"] = [[word.start(), word.end()] for word in list(re.finditer(r"\S+", request["title"]))[:8]]
        record = Engine(service()).run(validate_request(request), lambda event: None)["rows"][0]["record"]
        evidence = record["evidence"]
        self.assertEqual(evidence["evaluations"], 49)
        self.assertEqual(len(evidence["regions"]), 16)
        self.assertEqual(len(evidence["spans"]), 8)

    def test_multi_method_request_returns_explanations_for_each_head(self):
        few = service()
        few.zero = False
        request = payload("6way")
        request["methods"].append("fewshot_flat")
        rows = Engine(service(), few).run(validate_request(request), lambda event: None)["rows"]
        self.assertEqual([row["method"] for row in rows], ["clip_image_title", "fewshot_flat"])
        for row in rows:
            self.assertEqual(row["status"], "complete")
            self.assertEqual(len(row["record"]["evidence"]["regions"]), 16)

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
        for region in record["evidence"]["regions"]:
            self.assertLessEqual(region["x2"], 700)
            self.assertLessEqual(region["y2"], 1300)


if __name__ == "__main__":
    unittest.main()
