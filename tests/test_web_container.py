"""Container binding retains explicit Host/Origin boundaries."""

import unittest
from unittest.mock import patch

from fakeddit_v3.demo import InferenceService, make_server


class ContainerServerTests(unittest.TestCase):
    def test_container_bind_requires_explicit_origin(self):
        with self.assertRaises(ValueError):
            make_server(InferenceService(), host="0.0.0.0", port=0)

    def test_container_bind_and_origin(self):
        with patch("fakeddit_v3.demo.ThreadingHTTPServer") as server:
            make_server(InferenceService(), host="0.0.0.0", public_origin="http://127.0.0.1:8765")
            self.assertEqual(server.call_args.args[0], ("0.0.0.0", 8765))

    def test_origin_must_be_plain_http_origin(self):
        for origin in ["http://127.0.0.1:8765/path", "http://user:pass@localhost:8765", "null"]:
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                make_server(InferenceService(), host="0.0.0.0", public_origin=origin)

    def test_explicit_origin_is_used_without_trusting_forwarded_headers(self):
        from types import SimpleNamespace

        with patch("fakeddit_v3.demo.ThreadingHTTPServer") as server:
            make_server(InferenceService(), host="0.0.0.0", public_origin="http://127.0.0.1:8765")
            handler_class = server.call_args.args[1]
        handler = handler_class.__new__(handler_class)
        handler.server = SimpleNamespace(server_port=12345)
        handler.headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
        self.assertTrue(handler.allowed())
        handler.headers["Origin"] = "http://evil.example"
        self.assertFalse(handler.allowed())
        handler.headers = {"Host": "evil.example", "X-Forwarded-Host": "127.0.0.1:8765"}
        self.assertFalse(handler.allowed())
