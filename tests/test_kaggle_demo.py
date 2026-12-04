"""Queue, protocol, modality and two-task regression tests; no model downloads."""

import base64
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from fakeddit_v3.demo_inference import Engine
from fakeddit_v3.demo_native import DemoPromptHead
from fakeddit_v3.demo_service import Store, validate_request
from fakeddit_v3.demo_worker import Client, secret
from fakeddit_v3.encoding import unit


class KaggleDemoTests(unittest.TestCase):
    def test_unavailable_or_blank_kaggle_secret_has_actionable_sanitized_error(self):
        for response in [RuntimeError("private-backend-detail"), "", "   "]:
            client = Mock()
            if isinstance(response, Exception):
                client.get_secret.side_effect = response
            else:
                client.get_secret.return_value = response
            module = SimpleNamespace(UserSecretsClient=Mock(return_value=client))
            with (
                self.subTest(response=type(response).__name__),
                patch.dict(os.environ, {}, clear=True),
                patch.dict("sys.modules", {"kaggle_secrets": module}),
                self.assertRaisesRegex(RuntimeError, "DEMO_BROKER_URL.*Add-ons.*Secrets") as caught,
            ):
                secret("DEMO_BROKER_URL")
            self.assertNotIn("private-backend-detail", str(caught.exception))
            self.assertTrue(caught.exception.__suppress_context__)

    def test_connection_secret_can_come_from_environment_or_kaggle(self):
        with patch.dict(os.environ, {"DEMO_BROKER_URL": "https://fixture.example"}, clear=True):
            self.assertEqual(secret("DEMO_BROKER_URL"), "https://fixture.example")
        module = SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda _: "fixture"))
        with patch.dict(os.environ, {}, clear=True), patch.dict("sys.modules", {"kaggle_secrets": module}):
            self.assertEqual(secret("DEMO_WORKER_TOKEN"), "fixture")

    def payload(self, task="2way"):
        stream = io.BytesIO()
        Image.new("RGB", (3, 3)).save(stream, format="PNG")
        return dict(
            image=base64.b64encode(stream.getvalue()).decode(),
            title="A test image",
            task=task,
            pipeline="single",
            backbones=["metaclip2"],
            methods=["clip_image_title"],
        )

    def test_two_tasks_queue_lease_and_cancellation(self):
        store = Store(clock=lambda: 10)
        for task in ["2way", "6way"]:
            job = store.submit(validate_request(self.payload(task)))
            claimed = store.claim("qa-worker")
            self.assertNotIn("payload", job)
            self.assertEqual(claimed["payload"]["task"], task)
            with self.assertRaises(ValueError):
                store.update(job["id"], "wrong", {"status": "complete"})
            store.cancel(job["id"])
            with self.assertRaises(ValueError):
                store.update(job["id"], claimed["lease"], {"status": "complete"})

    def test_expired_worker_cannot_overwrite_reclaimed_job(self):
        clock = [0]
        store = Store(clock=lambda: clock[0], lease_seconds=10)
        job = store.submit(self.payload())
        first = store.claim("old")
        clock[0] = 11
        second = store.claim("new")
        with self.assertRaises(ValueError):
            store.update(job["id"], first["lease"], {"status": "complete"})
        store.update(job["id"], second["lease"], {"status": "complete"})
        self.assertEqual(store.get(job["id"])["status"], "complete")

    def test_modality_scores_and_independent_task_shapes(self):
        rng = np.random.default_rng(42)
        prototypes = {k: unit(rng.normal(size=(12, 8))).reshape(6, 2, 8) for k in ["image", "title"]}
        head = DemoPromptHead(prototypes)
        v, t = [unit(rng.normal(size=(2, 8))) for _ in range(2)]
        for task, n in [("2way", 2), ("6way", 6)]:
            for modality, index in [("image", 0), ("title", 1)]:
                head.demo_modality = modality
                r = head.predict(v, t, task)
                self.assertEqual(r["logits"].shape, (2, n))
                np.testing.assert_allclose(r["logits"], r["branches"][:, index])
            head.demo_modality = "image_title"
            r = head.predict(v, t, task)
            np.testing.assert_allclose(r["logits"], 0.75 * r["branches"][:, 0] + 0.25 * r["branches"][:, 1])

    def test_worker_client_disallows_plain_http_and_url_credentials(self):
        for url in ["http://example.com", "https://a:b@example.com", "https://example.com/path"]:
            with self.assertRaises(ValueError):
                Client(url, "x" * 32)

    def test_engine_rejects_replay_or_synthetic_as_live(self):
        for mode in ["saved_examples", "synthetic_demo"]:
            with self.assertRaises(ValueError):
                Engine(SimpleNamespace(mode=mode, zero=True))

    def test_unsupported_task_and_cascade_are_rejected(self):
        for override in [
            dict(task="3way"),
            dict(pipeline="cascade"),
        ]:
            payload = self.payload()
            payload.update(override)
            with self.assertRaises(ValueError):
                validate_request(payload)

    def test_independent_binary_fewshot_request_is_supported(self):
        payload = self.payload()
        payload.update(task="2way", methods=["fewshot_flat", "contextual_zero"])
        self.assertEqual(validate_request(payload)["task"], "2way")
