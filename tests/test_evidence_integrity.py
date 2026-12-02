"""Regression checks for explanation offsets, controls, orientation and replay."""

import base64
import copy
import io
import unittest

import numpy as np
from PIL import Image

from fakeddit_v3.demo import InferenceService
from fakeddit_v3.evidence import explain
from fakeddit_v3.output import prediction_record, validate_record


def predictor(image, text):
    logits = np.array([float("Paris" in text) + 2, 1.0])
    return dict(logits=logits, alpha=None, branches=None)


class EvidenceIntegrityTests(unittest.TestCase):
    def test_available_evidence_replay_checks_geometry_and_scores(self):
        text = "Paris has rain today"
        result = explain(
            predictor,
            Image.new("RGB", (8, 8)),
            text,
            "en",
            spans=[(0, 5)],
            rules={"grid_size": 2, "version": "SYNTHETIC-TEST", "audit_passed": True},
        )
        self.assertEqual(result["evidence_status"], "available")
        record = prediction_record(
            [3.0, 1.0],
            task="2way",
            language="en",
            evidence=result,
            metadata={"title": text, "image_size": [8, 8]},
        )
        for kind in ["box", "direction", "values", "selection"]:
            bad = copy.deepcopy(record)
            item = bad["evidence"]["interventions"][0]
            if kind == "box":
                next(x for x in bad["evidence"]["interventions"] if x["kind"] == "image")["x2"] = 99
            elif kind == "direction":
                item["direction"] = "increase"
            elif kind == "values":
                item["score_values_before"][0] += 1
            else:
                bad["evidence"]["selected_pairs"] = ["nonexistent"]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_record(bad)

    def test_decision_score_margin_and_invalid_rules(self):
        def probability_predict(image, text):
            result = predictor(image, text)
            p = np.exp(result["logits"] - max(result["logits"]))
            return {**result, "scores": p / p.sum()}

        result = explain(
            probability_predict,
            Image.new("RGB", (8, 8)),
            "Paris has rain today",
            "en",
            spans=[(0, 5)],
            rules={"grid_size": 2, "score_space": "decision_score", "score_kind": "fixed_rival_margin"},
        )
        prediction_record([3.0, 1.0], task="2way", language="en", evidence=result)
        for rules in [
            {"min_delta": float("nan")},
            {"min_delta": -0.1},
            {"grid_size": 9},
            {"score_space": "unknown"},
            {"controls_per_intervention": 0},
        ]:
            with self.subTest(rules=rules), self.assertRaises(ValueError):
                explain(predictor, Image.new("RGB", (8, 8)), "Paris has rain", "en", rules=rules)

    def test_full_gate_and_margin_contributions_are_recomputed(self):
        from fakeddit_v3.encoding import SyntheticEncoder
        from fakeddit_v3.models import HeadModel

        encoder = SyntheticEncoder()
        head = HeadModel(8, "gated").eval()
        calls = []

        def full_predict(image, text):
            prediction = {
                k: v[0]
                for k, v in head.predict(encoder.encode_images([image]), encoder.encode_texts([text])).items()
            }
            calls.append(prediction)
            return prediction

        result = explain(
            full_predict,
            Image.new("RGB", (8, 8), "red"),
            "Paris has no rain today",
            "en",
            spans=[(0, 5)],
            budget=11,
            rules={"grid_size": 2, "score_kind": "fixed_rival_margin"},
        )
        self.assertEqual(len(calls), result["evaluations"])
        target, rival = result["target"], result["rival"]
        self.assertAlmostEqual(
            sum(result["branch_contributions"]),
            float(calls[0]["logits"][target] - calls[0]["logits"][rival]),
            places=5,
        )
        for i, item in enumerate(result["interventions"], 1):
            np.testing.assert_allclose(item["gate_weights_after"], calls[i]["alpha"])
            branch = np.asarray(item["branch_logits_after"])
            gate = np.asarray(item["gate_weights_after"])
            np.testing.assert_allclose((branch * gate[:, None]).sum(0), item["logits_after"], atol=1e-6)

    def test_invalid_offsets_rejected_before_prediction(self):
        for spans, protected in [
            ([(0, 5), (2, 7)], []),
            ([(5, 6)], []),
            ([(False, 5)], []),
            ([(0, 5)], [(8, 100)]),
        ]:
            calls = []

            def counted(image, text, calls=calls):
                calls.append(text)
                return predictor(image, text)

            with self.subTest(spans=spans, protected=protected):
                with self.assertRaises(ValueError):
                    explain(
                        counted,
                        Image.new("RGB", (8, 8)),
                        "Paris has rain",
                        "en",
                        spans=spans,
                        protected_spans=protected,
                    )
                self.assertEqual(calls, [])

    def test_single_region_has_no_distinct_matched_control(self):
        result = explain(
            predictor, Image.new("RGB", (1, 1)), "Paris has rain", "en", rules={"grid_size": 1}, budget=3
        )
        self.assertFalse(any(r["control"] for r in result["interventions"]))
        self.assertIn("MATCHED_CONTROLS_INSUFFICIENT", result["evidence_reason_codes"])

    def test_unicode_offsets_and_matched_image_controls(self):
        text = "🙂 Paris không mưa hôm nay"
        result = explain(
            predictor,
            Image.new("RGB", (8, 6)),
            text,
            "vi",
            spans=[(2, 7)],
            budget=49,
            rules={"grid_size": 2, "controls_per_intervention": 3},
        )
        self.assertEqual(result["spans"][0]["text"], "Paris")
        for r in result["interventions"]:
            if r["kind"] == "image" and r["control"]:
                main = next(x for x in result["interventions"] if x["pair"] == r["pair"] and not x["control"])
                self.assertNotEqual((r["x1"], r["y1"]), (main["x1"], main["y1"]))
                self.assertEqual(r["x2"] - r["x1"], main["x2"] - main["x1"])
                self.assertEqual(r["y2"] - r["y1"], main["y2"] - main["y1"])
        for r in result["interventions"]:
            self.assertEqual(r["target"], result["target"])
            self.assertAlmostEqual(r["delta"], r["before"] - r["after"])

    def test_demo_exif_uses_displayed_coordinate_system(self):
        service = InferenceService(synthetic=True)
        image = Image.new("RGB", (8, 4), "red")
        exif = Image.Exif()
        exif[274] = 6
        stream = io.BytesIO()
        image.save(stream, format="JPEG", exif=exif)
        result = service.infer(
            dict(
                image=base64.b64encode(stream.getvalue()).decode(),
                title="Paris has rain today here",
                language="en",
            )
        )
        self.assertEqual(result["metadata"]["image_size"], [4, 8])
        display = Image.open(io.BytesIO(base64.b64decode(result["metadata"]["display_image"].split(",")[1])))
        self.assertEqual(display.size, (4, 8))
        self.assertIsNone(display.getexif().get(274))
        display.close()

    def test_replay_rejects_wrong_target_offsets_or_delta(self):
        text = "Paris has rain"
        evidence = explain(predictor, Image.new("RGB", (8, 8)), text, "en", spans=[(0, 5)], budget=12)
        result = prediction_record(
            [3.0, 1.0],
            task="2way",
            language="en",
            evidence=evidence,
            metadata={"title": text, "image_size": [8, 8]},
        )
        for mutation in ["target", "delta", "span", "status"]:
            bad = copy.deepcopy(result)
            if mutation == "target":
                bad["evidence"]["target"] = 1
            elif mutation == "delta":
                bad["evidence"]["interventions"][0]["delta"] += 1
            elif mutation == "span":
                bad["evidence"]["spans"][0]["text"] = "wrong"
            else:
                bad["evidence"]["evidence_status"] = "available"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_record(bad)
