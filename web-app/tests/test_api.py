import base64
import io
import unittest
from unittest.mock import Mock

from backend.application import create_app
from backend.broker import Broker
from backend.repository import MemoryRepository
from fastapi.testclient import TestClient
from PIL import Image


class ApiTests(unittest.TestCase):
    def test_all_methods_can_be_submitted_for_both_tasks(self):
        headers = self.session()
        run, code = self.launcher.launch.call_args.args
        token = self.broker.bootstrap(run, code)["token"]
        methods = ["clip_image_title", "contextual_zero", "fewshot_flat"]
        self.broker.worker_heartbeat(token, {"state": "ready", "capabilities": {"methods": methods}})
        image = io.BytesIO()
        Image.new("RGB", (4, 4)).save(image, format="PNG")
        for task in ("2way", "6way"):
            response = self.post(
                "/api/jobs",
                dict(
                    image=base64.b64encode(image.getvalue()).decode(),
                    title="Fresh input",
                    task=task,
                    pipeline="single",
                    methods=methods,
                    backbones=["metaclip2"],
                ),
                headers,
            )
            self.assertEqual(response.status_code, 201, response.text)

    def setUp(self):
        self.launcher = Mock()
        self.broker = Broker(MemoryRepository(), self.launcher, "test-key" * 8)
        self.client = TestClient(create_app(self.broker))
        self.headers = {"Origin": "http://testserver", "X-Demo-Client": "localhost"}

    def post(self, path, payload, headers=None):
        return self.client.post(path, json=payload, headers=headers or self.headers)

    def session(self):
        response = self.post("/api/connection", {})
        self.assertEqual(response.status_code, 200)
        return {**self.headers, "X-Web-Session": response.json()["session"]}

    def test_page_load_does_not_start_worker(self):
        for path in ["/", "/classifier", "/api/catalog", "/api/health", "/app.js", "/connection.js"]:
            self.assertEqual(self.client.get(path).status_code, 200, path)
        self.launcher.launch.assert_not_called()

    def test_cross_origin_cannot_launch(self):
        response = self.post(
            "/api/connection", {}, {"Origin": "https://evil.example", "X-Demo-Client": "localhost"}
        )
        self.assertEqual(response.status_code, 403)
        self.launcher.launch.assert_not_called()

    def test_connect_heartbeat_disconnect(self):
        headers = self.session()
        self.assertEqual(self.post("/api/connection/heartbeat", {}, headers).status_code, 200)
        token = headers["X-Web-Session"]
        self.assertEqual(self.post("/api/connection/disconnect", {"session": token}).status_code, 200)
        self.assertEqual(self.post("/api/connection/heartbeat", {}, headers).status_code, 401)

    def test_worker_requires_credentials_and_no_key_in_public_api(self):
        self.session()
        self.assertEqual(self.post("/worker/control", {}).status_code, 401)
        health = self.client.get("/api/health").json()
        for key in ["token", "bootstrap", "run", "username", "kernel"]:
            self.assertNotIn(key, health)

    def test_valid_image_prediction_contract_and_private_history(self):
        headers = self.session()
        run, code = self.launcher.launch.call_args.args
        token = self.broker.bootstrap(run, code)["token"]
        self.broker.worker_heartbeat(token, {"state": "ready"})
        image = io.BytesIO()
        Image.new("RGB", (4, 4)).save(image, format="PNG")
        payload = dict(
            image=base64.b64encode(image.getvalue()).decode(),
            title="A real custom title",
            task="2way",
            pipeline="single",
            methods=["clip_image_title"],
            backbones=["metaclip2"],
        )
        response = self.post("/api/jobs", payload, headers)
        self.assertEqual(response.status_code, 201, response.text)
        other = self.session()
        identity = response.json()["id"]
        self.assertEqual(self.client.get("/api/jobs/" + identity, headers=other).status_code, 404)
        self.assertEqual(self.client.get("/api/jobs", headers=other).json(), [])

    def test_no_secret_file_served(self):
        for path in ["/.env", "/pyproject.toml", "/backend/broker.py", "/kaggle/template.ipynb"]:
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_chunked_image_round_trip_keeps_exact_original_bytes(self):
        headers = self.session()
        run, code = self.launcher.launch.call_args.args
        auth = self.broker.bootstrap(run, code)["token"]
        worker_headers = {"Authorization": "Bearer " + auth}
        self.broker.worker_heartbeat(auth, {"state": "ready"})
        image = io.BytesIO()
        Image.new("RGB", (16, 16)).save(image, format="PNG")
        encoded = base64.b64encode(image.getvalue()).decode()
        chunks = [encoded[:40], encoded[40:]]
        upload = "a" * 32
        for i, data in enumerate(chunks):
            self.assertEqual(
                self.post(f"/api/uploads/{upload}/{i}", {"data": data}, headers).status_code, 200
            )
        payload = dict(
            image_upload={"id": upload, "parts": 2},
            title="A sample title",
            task="6way",
            pipeline="single",
            methods=["clip_image_title"],
            backbones=["metaclip2"],
        )
        response = self.post("/api/jobs", payload, headers)
        self.assertEqual(response.status_code, 201, response.text)
        claimed = self.post("/worker/claim", {}, worker_headers).json()["job"]
        received = []
        for i in range(2):
            part = self.post(
                "/worker/image", {"id": claimed["id"], "lease": claimed["lease"], "part": i}, worker_headers
            )
            self.assertEqual(part.status_code, 200, part.text)
            received.append(part.json()["data"])
        self.assertEqual(base64.b64decode("".join(received)), image.getvalue())
        self.assertEqual(
            self.post(
                "/worker/image", {"id": claimed["id"], "lease": "wrong", "part": 0}, worker_headers
            ).status_code,
            403,
        )
        bad = dict(payload, image_upload={"id": upload, "parts": 2})
        other = self.session()
        self.assertEqual(self.post("/api/jobs", bad, other).status_code, 410)

    def test_validation_errors_and_experiment_snapshots(self):
        headers = self.session()
        self.assertEqual(self.post("/api/jobs", {"image": "invalid"}, headers).status_code, 400)
        self.assertEqual(self.post("/api/uploads/bad/0", {"data": "x"}, headers).status_code, 400)
        self.assertEqual(
            self.post("/api/uploads/" + "b" * 32 + "/0", {"data": "%%%"}, headers).status_code, 400
        )
        self.assertEqual(
            self.client.post(
                "/api/connection/heartbeat",
                content="[]",
                headers={**headers, "Content-Type": "application/json"},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.get("/api/experiments/not-found").status_code, 404)
        index = self.client.get("/api/experiments").json()
        for row in index["runs"]:
            self.assertEqual(self.client.get("/api/experiments/" + row["id"]).status_code, 200)
        self.assertEqual(self.client.get("/api/jobs/bad", headers=headers).status_code, 404)
        self.assertEqual(self.client.get("/worker/runtime").status_code, 401)

    def test_worker_api_lifecycle_and_runtime_download(self):
        self.session()
        run, code = self.launcher.launch.call_args.args
        grant = self.post("/worker/bootstrap", {"run": run, "code": code})
        self.assertEqual(grant.status_code, 200)
        headers = {"Authorization": "Bearer " + grant.json()["token"]}
        runtime = self.client.get("/worker/runtime", headers=headers)
        self.assertEqual(runtime.status_code, 200)
        self.assertTrue(runtime.content.startswith(b"PK"))
        self.assertEqual(self.post("/worker/heartbeat", {"state": "loading"}, headers).status_code, 200)
        self.assertFalse(self.post("/worker/control", {}, headers).json()["stop"])
        self.assertEqual(self.post("/worker/unknown", {}, headers).status_code, 404)

    def test_invalid_json_content_type_and_session(self):
        self.assertEqual(
            self.client.post("/api/connection/disconnect", content="bad", headers=self.headers).status_code,
            415,
        )
        self.assertEqual(
            self.client.post(
                "/api/connection/disconnect",
                content="bad",
                headers={**self.headers, "Content-Type": "application/json"},
            ).status_code,
            400,
        )
        self.assertEqual(self.post("/api/connection/disconnect", []).status_code, 400)
        self.assertEqual(self.client.get("/api/health", headers={"X-Web-Session": "bad"}).status_code, 401)

    def test_display_image_is_chunked_private_and_history_is_lightweight(self):
        headers = self.session()
        run, code = self.launcher.launch.call_args.args
        token = self.broker.bootstrap(run, code)["token"]
        self.broker.worker_heartbeat(token, {"state": "ready"})
        job = self.broker.submit(
            headers["X-Web-Session"],
            dict(title="sample", task="6way", methods=["clip_image_title"], image="test"),
        )
        claimed = self.broker.claim(token, "worker")["job"]
        digest = "d" * 64
        worker_headers = {"Authorization": "Bearer " + token}
        for index, data in enumerate(["data:image/png;base64,", "fixture"]):
            response = self.post(
                "/worker/display",
                {"id": job["id"], "lease": claimed["lease"], "digest": digest, "part": index, "data": data},
                worker_headers,
            )
            self.assertEqual(response.status_code, 200, response.text)
        response = self.post(
            "/worker/update",
            {
                "id": job["id"],
                "lease": claimed["lease"],
                "update": {
                    "status": "complete",
                    "rows": [{"record": {"metadata": {"display_image_ref": {"sha256": digest, "parts": 2}}}}],
                },
            },
            worker_headers,
        )
        self.assertEqual(response.status_code, 200, response.text)
        prefix = f"/api/jobs/{job['id']}/display/{digest}/"
        parts = [self.client.get(prefix + str(i), headers=headers).json()["data"] for i in range(2)]
        self.assertEqual("".join(parts), "data:image/png;base64,fixture")
        self.assertNotIn("record", self.client.get("/api/jobs", headers=headers).json()[0]["rows"][0])
        other = self.session()
        self.assertEqual(self.client.get(prefix + "0", headers=other).status_code, 404)
        self.assertEqual(self.client.get(prefix + "3", headers=headers).status_code, 404)


if __name__ == "__main__":
    unittest.main()
