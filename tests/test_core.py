import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from fakeddit_v3.calibration import confidence_metrics, fit_temperature, select_threshold
from fakeddit_v3.common import file_hash
from fakeddit_v3.dataset import normalize_title, word_count
from fakeddit_v3.encoding import SyntheticEncoder, build_cache, load_cache
from fakeddit_v3.evaluation import metrics, partition_validate, select_support
from fakeddit_v3.evidence import explain
from fakeddit_v3.models import METHODS, fit_head, load_head, save_head
from fakeddit_v3.output import prediction_record, render_template, validate_record
from fakeddit_v3.protocol import seal, verify_lock


class CoreTests(unittest.TestCase):
    def test_grayscale_and_palette_occlusion_accept_rgb_fill(self):
        def predictor(image, text):
            return dict(logits=np.array([2.0, 1.0, 0.0, 0.0, 0.0, 0.0]))

        for mode in ["L", "P", "1", "RGBA", "CMYK"]:
            for mask_mode in ["mean", "blur"]:
                result = explain(
                    predictor,
                    Image.new(mode, (8, 8)),
                    "Some title words stay here",
                    "en",
                    budget=9,
                    rules=dict(grid_size=2, mask_mode=mask_mode),
                )
                self.assertEqual(result["evaluations"], 9)

    def test_blur_occlusion_replays_logits_and_respects_budget(self):
        pixels = (np.indices((12, 12)).sum(0) % 2 * 255).astype("uint8")
        image = Image.fromarray(np.stack([pixels] * 3, axis=-1))

        def predictor(img, text):
            return dict(logits=np.array([np.asarray(img).var() / 1000, 1, 0, 0, 0, 0]))

        result = explain(
            predictor,
            image,
            "A title stays unchanged in this audit",
            "en",
            budget=9,
            rules=dict(score_kind="fixed_rival_margin", grid_size=2, mask_mode="blur", version="test"),
        )
        self.assertEqual(result["evaluations"], 9)
        self.assertEqual(len(result["interventions"]), 8)
        for record in result["interventions"]:
            before, after = np.array(record["logits_before"]), np.array(record["logits_after"])
            c, q = record["target"], record["rival"]
            self.assertAlmostEqual(record["delta"], (before[c] - before[q]) - (after[c] - after[q]))
            self.assertEqual(record["mask_mode"], "blur")
        self.assertEqual(result["evidence_status"], "insufficient")

    def test_margin_explanation_ignores_common_logit_shifts(self):
        def predictor(image, text):
            shift = len(text) * 10
            logits = np.array([3, 2, 1, 0, 0, 0], dtype=float) + shift
            return dict(logits=logits, alpha=np.array([1.0, 0.0, 0.0]), branches=np.tile(logits, (3, 1)))

        result = explain(
            predictor,
            Image.new("RGB", (8, 8)),
            "Some original title words here",
            "en",
            spans=[(0, 4)],
            budget=5,
            rules=dict(version="test", score_kind="fixed_rival_margin"),
        )
        self.assertEqual(result["target"], 0)
        self.assertEqual(result["rival"], 1)
        self.assertTrue(all(r["delta"] == 0 for r in result["interventions"]))
        self.assertAlmostEqual(sum(result["branch_contributions"]), 1)
        self.assertEqual(result["evidence_status"], "insufficient")

    def test_gate_repair_uniform_initialization_and_replay(self):
        from fakeddit_v3.models import EXPERIMENTAL_METHODS, HeadModel

        rng = np.random.default_rng(37)
        v = rng.normal(size=(12, 4)).astype("float32")
        t = rng.normal(size=(12, 4)).astype("float32")
        for method in ["gated_uniform", "gated_regularized"]:
            pred = HeadModel(4, method).predict(v, t)
            np.testing.assert_allclose(pred["alpha"], 1 / 3, atol=1e-7)
        with tempfile.TemporaryDirectory() as directory:
            for method in EXPERIMENTAL_METHODS:
                model = fit_head(v, t, np.arange(12) % 6, method, 11, epochs=2)
                pred = model.predict(v, t)
                np.testing.assert_allclose(pred["alpha"].sum(1), 1, atol=1e-6)
                path = Path(directory) / method
                save_head(model, path)
                np.testing.assert_array_equal(load_head(path).predict(v, t)["logits"], pred["logits"])

    def test_changed_image_is_rejected_before_encoder_or_cache_publication(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "image.png"
            Image.new("RGB", (8, 8), "red").save(image)
            row = dict(
                id="a", text="A red image of something here", image=str(image), image_sha256=file_hash(image)
            )
            Image.new("RGB", (8, 8), "blue").save(image)
            encoder = Mock(wraps=SyntheticEncoder())
            encoder.metadata = SyntheticEncoder.metadata
            output = Path(d) / "cache"
            with self.assertRaisesRegex(ValueError, "Image hash mismatch"):
                build_cache(encoder, [row], "synthetic", output)
            encoder.encode_images.assert_not_called()
            encoder.encode_texts.assert_not_called()
            self.assertFalse(output.exists())

    def test_word_rule(self):
        self.assertEqual(word_count("don't state-of-the-art ... 123"), 5)
        self.assertEqual(normalize_title("a&nbsp;<b>cafe\u0301</b>  cat"), "a café cat")

    def test_metrics_fixed_six_classes(self):
        m = metrics(np.arange(6), np.arange(6))
        self.assertEqual(m["macro_f1"], 1)
        self.assertEqual(metrics([0], [1])["macro_f1"], 0)

    def test_support_no_silent_quota_change(self):
        rows = [dict(id=str(i), group_id=str(i), label=i % 6, split="train") for i in range(12)]
        self.assertEqual(len(select_support(rows, 2, 11)), 12)
        with self.assertRaises(ValueError):
            select_support(rows, 3, 11)
        with self.assertRaises(ValueError):
            select_support([dict(rows[0], split="test")], 1, 11)

    def test_partition_disjoint_groups(self):
        rows = [dict(id=str(i), group_id=str(i), label=i % 6, split="dev") for i in range(120)]
        roles = partition_validate(rows)
        self.assertEqual(set(roles.values()), {"dev_model", "cal_fit", "cal_eval", "dev_review"})
        self.assertEqual(len(roles), 120)

    def test_cache_rejects_fingerprint_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "image.png"
            Image.new("RGB", (8, 8), "red").save(image)
            rows = [dict(id="a", text="A red image of something here", image=str(image))]
            out = Path(d) / "cache"
            cache = build_cache(SyntheticEncoder(), rows, "synthetic", out)
            self.assertAlmostEqual(np.linalg.norm(cache["v"][0]), 1, places=5)
            self.assertEqual(load_cache(out, cache["fingerprint"])["ids"], ["a"])
            with self.assertRaises(ValueError):
                load_cache(out, "wrong")
            with self.assertRaises(FileExistsError):
                build_cache(SyntheticEncoder(), rows, "synthetic", out)
            with self.assertRaises(ValueError):
                build_cache(SyntheticEncoder(), [dict(rows[0], label=0)], "s", Path(d) / "bad")

    def test_all_models_replay_and_gate(self):
        import torch

        rng = np.random.default_rng(1)
        v = rng.normal(size=(12, 4)).astype("float32")
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        t = v[:, ::-1].copy()
        y = np.arange(12) % 6
        with tempfile.TemporaryDirectory() as d:
            for method in METHODS:
                model = fit_head(v, t, y, method, 11, epochs=2)
                with torch.no_grad():
                    result = model(torch.from_numpy(v), torch.from_numpy(t))
                self.assertEqual(result["logits"].shape, (12, 6))
                if result["alpha"] is not None:
                    np.testing.assert_allclose(result["alpha"].sum(1).numpy(), 1, atol=1e-6)
                    np.testing.assert_allclose(
                        (result["alpha"][..., None] * result["branches"]).sum(1).numpy(),
                        result["logits"].numpy(),
                        atol=1e-6,
                    )
                p = Path(d) / method
                save_head(model, p)
                replay = load_head(p)
                np.testing.assert_array_equal(replay.predict(v, t)["logits"], model.predict(v, t)["logits"])
                before = model.predict(v, t)["logits"].copy()
                metrics(y[::-1], before.argmax(1))
                np.testing.assert_array_equal(before, model.predict(v, t)["logits"])

    def test_temperature_and_review(self):
        z = np.eye(6) * 3
        y = np.arange(6)
        temp = fit_temperature(z, y)
        self.assertGreater(temp, 0)
        np.testing.assert_array_equal(z.argmax(1), (z / temp).argmax(1))
        self.assertLessEqual(confidence_metrics(z, y, temp)["nll"], confidence_metrics(z, y)["nll"])
        review = select_threshold(z, y, temp)
        self.assertGreaterEqual(review["coverage"], 0.5)

    def test_interventions_fixed_target_and_full_predictor(self):
        calls = []

        def predictor(image, text):
            calls.append(text)
            return dict(
                logits=np.array([len(text) / 10, 1, 0, 0, 0, 0.0]),
                alpha=np.array([0.2, 0.3, 0.5]),
                branches=np.ones((3, 6)),
            )

        result = explain(
            predictor,
            Image.new("RGB", (12, 8), "red"),
            "Not Paris but London has rain today",
            "en",
            spans=[(14, 20)],
            budget=10,
        )
        self.assertLessEqual(len(calls), 10)
        self.assertTrue(all(x["target"] == result["target"] for x in result["interventions"]))
        self.assertEqual(result["spans"][0]["text"], "London")

    def test_status_independence_and_template(self):
        record = prediction_record(
            np.array([10, 0, 0, 0, 0, 0]),
            language="en",
            temperature=1,
            threshold=0.5,
            calibrated_languages=["en"],
            execution_mode="synthetic_demo",
        )
        validate_record(record)
        self.assertEqual(record["prediction_status"], "accepted")
        self.assertEqual(record["evidence_status"], "not_computed")
        self.assertIn("EXPLANATION_NOT_RUN", record["evidence_reason_codes"])
        self.assertIn("chưa", render_template(record).lower())

    def test_explanation_keeps_target_after_prediction_flips(self):
        calls = []

        def predict(image, text):
            calls.append(text)
            return {
                "logits": np.array([2 if "London" in text else 0, 1, 0, 0, 0, 0]),
                "alpha": None,
                "branches": None,
            }

        result = explain(
            predict,
            Image.new("RGB", (8, 8)),
            "Not Paris but London has rain today",
            "en",
            spans=[(14, 20)],
            protected_spans=[(0, 9)],
            budget=5,
        )
        deleted = next(r for r in result["interventions"] if r["kind"] == "text" and not r["control"])
        self.assertEqual(deleted["target"], 0)
        self.assertEqual(deleted["delta"], 2)
        self.assertEqual(result["evidence_status"], "insufficient")
        self.assertLessEqual(len(calls), 5)

    def test_protocol_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model"
            p.write_text("x")
            fields = {
                k: k
                for k in [
                    "cohort",
                    "support",
                    "seeds",
                    "preprocessing",
                    "classifier",
                    "calibration",
                    "threshold",
                ]
            }
            lock = seal(fields, [p], Path(d) / "lock.json")
            verify_lock(lock)
            p.write_text("modified")
            with self.assertRaises(ValueError):
                verify_lock(lock)


if __name__ == "__main__":
    unittest.main()
