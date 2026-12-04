"""Exercise supervisor decisions without importing or starting the notebook entrypoint."""

import ast
import copy
import hashlib
import signal
import subprocess
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text())
    tree.body = [
        node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


class LifecycleTests(unittest.TestCase):
    def namespace(self):
        child = Mock(pid=123)
        child.poll.return_value = None
        child.wait.return_value = 0
        state = {"stopped": False}
        stop = Mock()
        stop.is_set.side_effect = lambda: state["stopped"]
        stop.set.side_effect = lambda: state.update(stopped=True)
        stop.wait.side_effect = [False, True]
        namespace = dict(
            child=child,
            child_lock=threading.RLock(),
            stop=stop,
            last_contact=0,
            deadline=20000,
            worker_token="test",
            time=SimpleNamespace(monotonic=Mock(return_value=100)),
            os=SimpleNamespace(killpg=Mock()),
            subprocess=subprocess,
            post=Mock(return_value={"stop": True}),
        )
        definitions(ROOT / "kaggle/notebook_bootstrap.py", {"supervise", "terminate_child"}, namespace)
        return namespace

    def test_last_browser_stop_kills_entire_worker_process_group(self):
        ns = self.namespace()
        ns["supervise"]()
        ns["os"].killpg.assert_called_once_with(123, signal.SIGTERM)
        ns["post"].assert_called_once_with("/worker/control", {}, "test")

    def test_disconnected_backend_stops_after_ninety_seconds(self):
        ns = self.namespace()
        ns["post"].side_effect = OSError("offline")
        ns["supervise"]()
        ns["os"].killpg.assert_called_once_with(123, signal.SIGTERM)

    def test_one_transient_error_does_not_stop_worker(self):
        ns = self.namespace()
        ns["post"].side_effect = OSError("offline")
        ns["time"].monotonic.return_value = 30
        ns["supervise"]()
        ns["os"].killpg.assert_not_called()

    def test_runtime_ceiling_stops_even_if_browser_is_alive(self):
        ns = self.namespace()
        ns["deadline"] = 50
        ns["post"].return_value = {"stop": False}
        ns["supervise"]()
        ns["os"].killpg.assert_called_once_with(123, signal.SIGTERM)

    def test_hung_model_process_is_force_killed(self):
        ns = self.namespace()
        ns["child"].wait.side_effect = [subprocess.TimeoutExpired("worker", 10), 0]
        ns["terminate_child"]()
        self.assertEqual(
            [call.args[1] for call in ns["os"].killpg.call_args_list], [signal.SIGTERM, signal.SIGKILL]
        )

    def test_already_exited_process_needs_no_kill(self):
        ns = self.namespace()
        ns["child"].poll.return_value = 0
        ns["terminate_child"]()
        ns["os"].killpg.assert_not_called()

    def test_cloud_client_reassembles_image_without_changing_worker_engine(self):
        class Base:
            def post(self, path, body):
                if path == "/worker/claim":
                    return {
                        "job": {
                            "id": "job",
                            "lease": "lease",
                            "payload": {"image_upload": {"id": "img", "parts": 2}},
                        }
                    }
                return {"data": ["original-", "bytes"][body["part"]]}

        ns = definitions(
            ROOT / "kaggle/run_worker.py", {"CloudClient"}, {"demo_worker": SimpleNamespace(Client=Base)}
        )
        result = ns["CloudClient"]().post("/worker/claim", {})
        self.assertEqual(result["job"]["payload"], {"image": "original-bytes"})

    def test_worker_chunks_display_image_without_mutating_original_record(self):
        calls = []

        class Base:
            def post(self, path, body):
                calls.append((path, body))
                return {"ok": True}

        ns = definitions(
            ROOT / "kaggle/run_worker.py",
            {"CloudClient"},
            {"demo_worker": SimpleNamespace(Client=Base), "copy": copy, "hashlib": hashlib},
        )
        client = ns["CloudClient"]()
        original = {
            "id": "job",
            "lease": "lease",
            "update": {
                "rows": [{"record": {"metadata": {"display_image": "data:image/png;base64,fixture"}}}]
            },
        }
        client.post("/worker/update", original)
        self.assertIn("display_image", original["update"]["rows"][0]["record"]["metadata"])
        self.assertEqual(calls[0][0], "/worker/display")
        self.assertEqual(calls[0][1]["data"], "data:image/png;base64,fixture")
        self.assertIn("display_image_ref", calls[-1][1]["update"]["rows"][0]["record"]["metadata"])
        client.post("/worker/update", original)
        self.assertEqual(sum(path == "/worker/display" for path, _ in calls), 1)


if __name__ == "__main__":
    unittest.main()
