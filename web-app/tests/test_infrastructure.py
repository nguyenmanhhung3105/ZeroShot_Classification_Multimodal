import json
import os
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.launcher import KaggleLauncher
from backend.repository import RedisRepository


class InfrastructureTests(unittest.TestCase):
    def test_private_notebook_has_only_scoped_grant_not_master_key(self):
        env = {
            "PUBLIC_ORIGIN": "https://fixture.example",
            "KAGGLE_KERNEL_ID": "fixture/private-web-worker",
            "KAGGLE_API_TOKEN": "MASTER-KEY-NEVER-IN-NOTEBOOK",
        }
        observed = {}

        def capture(args, **kwargs):
            folder = Path(args[args.index("-p") + 1])
            observed["meta"] = json.loads((folder / "kernel-metadata.json").read_text())
            observed["nb"] = (folder / "worker.ipynb").read_text()
            self.assertEqual(kwargs["timeout"], 40)
            self.assertTrue(kwargs["capture_output"])

        with (
            patch.dict(os.environ, env, clear=True),
            patch("backend.launcher.subprocess.run", side_effect=capture),
        ):
            KaggleLauncher().launch("fixture-run", "scoped-bootstrap")
        self.assertTrue(observed["meta"]["is_private"])
        self.assertNotIn(env["KAGGLE_API_TOKEN"], observed["nb"])
        self.assertIn("scoped-bootstrap", observed["nb"])

    def test_invalid_origin_or_missing_credentials_never_launches(self):
        for overrides in [
            {"PUBLIC_ORIGIN": "http://fixture.example"},
            {"PUBLIC_ORIGIN": "https://a:b@fixture.example"},
            {"KAGGLE_KERNEL_ID": "bad/path/traversal"},
            {"KAGGLE_API_TOKEN": ""},
        ]:
            env = dict(
                PUBLIC_ORIGIN="https://fixture.example",
                KAGGLE_KERNEL_ID="fixture/private-web-worker",
                KAGGLE_API_TOKEN="test",
            )
            env.update(overrides)
            with patch.dict(os.environ, env, clear=True), patch("backend.launcher.subprocess.run") as run:
                with self.assertRaises(ValueError):
                    KaggleLauncher().launch("id", "code")
                run.assert_not_called()

    def test_legacy_key_auth_and_subprocess_timeout(self):
        env = dict(
            PUBLIC_ORIGIN="https://fixture.example",
            KAGGLE_KERNEL_ID="fixture/private-web-worker",
            KAGGLE_USERNAME="fixture",
            KAGGLE_KEY="test",
        )
        with (
            patch.dict(os.environ, env, clear=True),
            patch("backend.launcher.subprocess.run", side_effect=subprocess.TimeoutExpired("kaggle", 40)),
        ):
            with self.assertRaises(subprocess.TimeoutExpired):
                KaggleLauncher().launch("id", "code")

    def test_redis_uses_https_and_authenticated_post_without_url_token(self):
        for url in ["http://fixture.example", "https://a:b@fixture.example", "https://fixture.example/path"]:
            with self.assertRaises(ValueError):
                RedisRepository(url, "token")
        repo = RedisRepository("https://fixture.example", "test-secret")
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"result":"value"}'
        repo.opener = SimpleNamespace(open=Mock(return_value=response))
        self.assertEqual(repo.command("GET", "key"), "value")
        request = repo.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://fixture.example")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        response.read.return_value = b'{"error":"private detail"}'
        with self.assertRaisesRegex(OSError, "State storage rejected"):
            repo.command("GET", "key")

    def test_cas_retries_on_concurrent_write_and_expires_state(self):
        repo = RedisRepository("https://fixture.example", "test")
        repo.command = Mock(side_effect=[None, 0, '{"count":3}', 1])

        def increment(state):
            state["count"] += 1
            return state["count"]

        self.assertEqual(repo.mutate("x", {"count": 0}, increment, ttl=900), 4)
        last = repo.command.call_args.args
        self.assertEqual(last[0], "EVAL")
        self.assertEqual(last[-1], 900)
        self.assertEqual(json.loads(last[-2]), {"count": 4})
        repo.command = Mock(side_effect=[None, 0] * 12)
        with self.assertRaises(OSError):
            repo.mutate("x", {"count": 0}, increment)

    def test_read_returns_independent_default(self):
        repo = RedisRepository("https://fixture.example", "test")
        repo.command = Mock(return_value=None)
        default = {"items": []}
        repo.read("x", default)["items"].append(1)
        self.assertEqual(default, {"items": []})
        repo.command.return_value = '{"ok":true}'
        self.assertTrue(repo.read("x")["ok"])


if __name__ == "__main__":
    unittest.main()
