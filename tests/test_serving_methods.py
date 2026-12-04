"""All task/method routes use fresh features and independent saved classifiers."""

import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from fakeddit_v3.common import digest, file_hash
from fakeddit_v3.demo_inference import Engine
from fakeddit_v3.demo_service import validate_request
from fakeddit_v3.serving import ServingHead, ServingService, load_services, restore


class ContextFixture:
    def __init__(self, classes):
        self.classes = classes
        self.seen = None

    def predict_pair(self, v, t, cv, ct, *, grouping_seed):
        self.seen = (v.copy(), t.copy(), cv.copy(), ct.copy(), grouping_seed)
        return {"logits": np.arange(self.classes, dtype=float)}


class ServingMethodsTests(unittest.TestCase):
    def test_bundle_loader_validates_runtime_and_artifacts_before_serving(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = dict(
                checkpoint_sha256="fixture",
                tokenizer_files={"fixture": "hash"},
                model_config_sha256="fixture",
                preprocessing="fixture",
                context_length=77,
                dtype="torch.float32",
                revision="fixture",
                dependencies={
                    "torch": "2.11.0",
                    "Pillow": "13.0.0",
                    "open_clip_torch": "3.3.0",
                    "transformers": "4.57.6",
                },
            )
            (root / "runtime-lock.json").write_text(json.dumps(runtime))
            # Tiny synthetic fixture, never loads project model weights or feature caches.
            spec = {
                task: {
                    "__class__": "fakeddit_v3.zero_context.ContextualZeroHead",
                    "attributes": {"task": task},
                }
                for task in ("2way", "6way")
            }
            (root / "frozen_zero.json").write_text(json.dumps(spec))
            np.savez(root / "frozen_zero.npz", fixture=np.array([1]))
            v = np.tile([1.0, 0.0], (149, 1))
            np.savez(root / "train_context.npz", v=v, t=v)
            for task, n in [("2way", 2), ("6way", 6)]:
                np.savez(
                    root / f"head_{task}_11.npz",
                    weight=np.ones((n, 9)),
                    bias=np.arange(n),
                    classes=np.arange(n),
                )
            manifest = dict(
                version="final_serving_v1", artifacts={p.name: file_hash(p) for p in root.iterdir()}
            )
            manifest["fingerprint"] = digest(manifest)
            (root / "serving-manifest.json").write_text(json.dumps(manifest))
            encoder = SimpleNamespace(metadata=runtime)
            services = load_services(root, encoder)
            self.assertEqual(set(services), {"fewshot_flat", "contextual_zero"})
            self.assertEqual(
                services["fewshot_flat"].head.predict(v[:1], v[:1], "2way")["logits"].shape, (1, 2)
            )
            encoder.metadata = dict(runtime, preprocessing="changed")
            with self.assertRaisesRegex(ValueError, "encoder mismatch"):
                load_services(root, encoder)
            (root / "frozen_zero.json").write_text("modified")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                load_services(root, SimpleNamespace(metadata=runtime))
        with self.assertRaisesRegex(ValueError, "Unsupported frozen scorer"):
            restore({"__class__": "os.system", "attributes": {}}, {})

    def test_all_six_routes_with_and_without_intervention_explanations(self):
        class Encoder:
            metadata = {"execution_mode": "live_inference", "fixture": True}

            def encode_images(self, images):
                return np.tile([1.0, 0.0], (len(images), 1))

            def encode_texts(self, texts):
                return np.tile([0.0, 1.0], (len(texts), 1))

        encoder = Encoder()
        models = {
            task: {"weight": np.zeros((n, 9)), "bias": np.arange(n)} for task, n in [("2way", 2), ("6way", 6)]
        }
        contexts = {task: ContextFixture(n) for task, n in [("2way", 2), ("6way", 6)]}
        v, t = encoder.encode_images([None] * 150), encoder.encode_texts([""] * 150)
        services = {
            method: ServingService(
                encoder,
                ServingHead(method, models, contexts, v, t),
                metadata={"method_version": "fixture", "tasks": ["2way", "6way"]},
            )
            for method in ("fewshot_flat", "contextual_zero")
        }
        zero = ServingService(
            encoder,
            ServingHead("fewshot_flat", models, contexts, v, t),
            metadata={"method_version": "fixture"},
        )
        zero.zero = True
        engine = Engine(zero, services=services)
        output = BytesIO()
        Image.new("RGB", (32, 32), "blue").save(output, format="PNG")
        for task in ("2way", "6way"):
            for explain in (False, True):
                payload = validate_request(
                    dict(
                        image=base64.b64encode(output.getvalue()).decode(),
                        title="A blue image",
                        task=task,
                        pipeline="single",
                        backbones=["metaclip2"],
                        methods=["clip_image_title", "contextual_zero", "fewshot_flat"],
                        language="en",
                        explain=explain,
                        spans=[[2, 6]],
                    )
                )
                result = engine.run(payload, lambda update: None)
                self.assertEqual([row["status"] for row in result["rows"]], ["complete"] * 3)
                for row in result["rows"]:
                    record = row["record"]
                    self.assertEqual(record["task"], task)
                    self.assertEqual(record["execution_mode"], "live_inference")
                    self.assertEqual(len(record["raw_scores"]), 2 if task == "2way" else 6)
        self.assertEqual(
            services["contextual_zero"].calibration["evidence_rules"]["score_space"], "decision_score"
        )

    def test_fewshot_uses_distinct_heads_for_both_tasks(self):
        models = {
            task: {"weight": np.ones((n, 9)), "bias": np.arange(n)} for task, n in [("2way", 2), ("6way", 6)]
        }
        head = ServingHead("fewshot_flat", models, {}, np.ones((150, 2)), np.ones((150, 2)))
        for task, n in [("2way", 2), ("6way", 6)]:
            result = head.predict(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), task)
            self.assertEqual(result["logits"].shape, (1, n))
            self.assertIsNone(result["branches"])

    def test_contextual_keeps_task_specific_fixed_context_for_every_query(self):
        contexts = {task: ContextFixture(n) for task, n in [("2way", 2), ("6way", 6)]}
        v = np.tile([1.0, 0.0], (150, 1))
        t = np.tile([0.0, 1.0], (150, 1))
        head = ServingHead("contextual_zero", {}, contexts, v, t)
        for task, count in [("2way", 149), ("6way", 74)]:
            result = head.predict(v[:1], t[:1], task)
            self.assertEqual(len(contexts[task].seen[2]), count)
            self.assertEqual(result["context_samples"], count)
            self.assertEqual(contexts[task].seen[-1], 11)
        with self.assertRaises(ValueError):
            head.predict(v[:1], t[:1], "other")


if __name__ == "__main__":
    unittest.main()
