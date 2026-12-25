import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from backend.broker import Broker, Problem
from backend.repository import MemoryRepository


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.now = [1000.0]
        self.launcher = Mock()
        self.broker = Broker(
            MemoryRepository(), self.launcher, "test-signing-key-" * 3, clock=lambda: self.now[0]
        )

    def connect(self):
        return self.broker.connect(None, "test-ip")["session"]

    def ready(self):
        run, bootstrap = self.launcher.launch.call_args.args
        auth = self.broker.bootstrap(run, bootstrap)["token"]
        self.broker.worker_heartbeat(
            auth, {"state": "ready", "capabilities": {"methods": ["clip_image_title"]}}
        )
        return auth

    def test_old_daily_counter_does_not_block_new_launch(self):
        day = str(int(self.now[0] // 86400))
        self.broker._control(lambda state: state.update(starts={day: 999}))
        self.assertEqual(self.broker.connect(None, 'test-ip')['phase'], 'queued')
        self.launcher.launch.assert_called_once()

    def test_reading_status_never_starts_notebook(self):
        self.assertEqual(self.broker.status(None)["phase"], "disconnected")
        self.launcher.launch.assert_not_called()

    def test_simultaneous_connects_launch_once(self):
        with ThreadPoolExecutor(4) as pool:
            sessions = list(pool.map(lambda _: self.connect(), range(4)))
        self.assertEqual(len(set(sessions)), 4)
        self.launcher.launch.assert_called_once()

    def test_bootstrap_once_and_ready_only_after_model_heartbeat(self):
        token = self.connect()
        run, code = self.launcher.launch.call_args.args
        auth = self.broker.bootstrap(run, code)["token"]
        self.assertFalse(self.broker.status(token)["online"])
        with self.assertRaises(Problem):
            self.broker.bootstrap(run, code)
        self.broker.worker_heartbeat(auth, {"state": "loading"})
        self.assertEqual(self.broker.status(token)["phase"], "loading")
        self.broker.worker_heartbeat(auth, {"state": "ready"})
        self.assertTrue(self.broker.status(token)["online"])

    def test_last_tab_disconnect_stops_but_other_tab_keeps_worker_alive(self):
        a, b = self.connect(), self.connect()
        auth = self.ready()
        self.broker.disconnect(a)
        self.now[0] += 10
        self.assertFalse(self.broker.control(auth)["stop"])
        self.broker.disconnect(b)
        self.now[0] += 31
        self.assertTrue(self.broker.control(auth)["stop"])
        self.assertEqual(self.broker.status(None)["phase"], "stopping")

    def test_abrupt_close_expires_without_beacon(self):
        self.connect()
        auth = self.ready()
        self.now[0] += 121
        self.assertTrue(self.broker.control(auth)["stop"])

    def test_history_and_job_access_are_scoped_to_session(self):
        a, b = self.connect(), self.connect()
        auth = self.ready()
        payload = dict(
            title="Private title",
            task="2way",
            methods=["clip_image_title"],
            backbones=["metaclip2"],
            image="private",
        )
        job = self.broker.submit(a, payload)
        self.assertNotIn("payload", job)
        self.assertEqual(self.broker.history(b), [])
        with self.assertRaises(Problem):
            self.broker.get_job(b, job["id"])
        claimed = self.broker.claim(auth, "test-worker")["job"]
        self.assertEqual(claimed["payload"]["image"], "private")
        self.broker.update(auth, job["id"], claimed["lease"], {"status": "complete", "rows": []})
        self.assertEqual(self.broker.get_job(a, job["id"])["status"], "complete")

    def test_long_three_method_run_keeps_lease_with_heartbeats(self):
        token = self.connect()
        auth = self.ready()
        job = self.broker.submit(token, dict(title='x', task='6way', methods=['clip_image_title'], image='x'))
        claimed = self.broker.claim(auth, 'w')['job']
        for _ in range(40):  # 400 simulated seconds; no real waiting/GPU work.
            self.now[0] += 10
            self.broker.status(token, touch=True)
            self.broker.worker_heartbeat(auth, {'state': 'busy'})
            self.broker.update(auth, job['id'], claimed['lease'], {})
        self.broker.update(auth, job['id'], claimed['lease'], {'status': 'complete', 'rows': []})
        self.assertEqual(self.broker.get_job(token, job['id'])['status'], 'complete')

    def test_cancel_rejects_late_worker_result(self):
        token = self.connect()
        auth = self.ready()
        job = self.broker.submit(token, dict(title="x", task="6way", methods=["clip_image_title"], image="x"))
        claimed = self.broker.claim(auth, "w")["job"]
        self.broker.cancel(token, job["id"])
        with self.assertRaises(Problem):
            self.broker.update(auth, job["id"], claimed["lease"], {"status": "complete"})

    def test_failed_launch_is_sanitized_and_not_reported_ready(self):
        self.launcher.launch.side_effect = RuntimeError("SECRET username private-key")
        result = self.broker.connect(None, "ip")
        self.assertEqual(result["phase"], "failed")
        self.assertNotIn("SECRET", str(result))

    def test_launch_timeout_is_not_retried_automatically(self):
        token = self.connect()
        for _ in range(24):
            self.now[0] += 50
            self.broker.status(token, touch=True)
        self.now[0] += 1
        self.assertEqual(self.broker.status(token)["phase"], "failed")
        self.launcher.launch.assert_called_once()

    def test_expired_bootstrap_and_unknown_worker_are_rejected(self):
        self.connect()
        run, code = self.launcher.launch.call_args.args
        self.now[0] += 1201
        with self.assertRaises(Problem):
            self.broker.bootstrap(run, code)
        with self.assertRaises(Problem):
            self.broker.control("wrong")

    def test_public_state_contains_no_infrastructure_credentials(self):
        token = self.connect()
        auth = self.ready()
        result = self.broker.status(token)
        for value in [auth, self.launcher.launch.call_args.args[1], self.launcher.launch.call_args.args[0]]:
            self.assertNotIn(value, str(result))


if __name__ == "__main__":
    unittest.main()
