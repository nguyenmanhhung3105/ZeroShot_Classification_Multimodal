"""Outbound-only Kaggle worker. Credentials come from Kaggle Secrets or environment."""

import json
import os
import threading
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


def secret(name):
    value = os.environ.get(name)
    if value and value.strip():
        return value
    try:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Empty secret")
    except Exception:
        raise RuntimeError(
            f"Không truy cập được {name}. Trong Kaggle: Add-ons → Secrets, "
            "tạo đúng tên Secret, nhập giá trị và bật quyền dùng cho notebook này; chạy lại cell. "
            "Lấy URL tunnel và mã phiên từ Thiết lập kết nối trên web local."
        ) from None
    return value


class Client:
    def __init__(self, url, token):
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("DEMO_BROKER_URL phải là HTTPS origin, không có user/password/path")
        if len(token) < 24:
            raise ValueError("DEMO_WORKER_TOKEN quá ngắn")
        self.url, self.token = url.rstrip("/"), token

        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                raise HTTPError(req.full_url, code, "Gateway redirects are disabled", headers, fp)

        self.opener = build_opener(NoRedirect)

    def post(self, path, body):
        request = Request(
            self.url + path,
            data=json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.token},
            method="POST",
        )
        with self.opener.open(request, timeout=20) as response:
            return json.load(response)


def run(runtime_lock, bank, bundle=None, max_seconds=14400):
    import numpy as np
    import torch

    from .common import digest, read_json
    from .demo import InferenceService
    from .demo_inference import Engine
    from .demo_native import DemoPromptHead as FrozenPromptHead
    from .encoding import MetaCLIPEncoder
    from .zeroshot import validate_bank

    if not torch.cuda.is_available():
        raise RuntimeError("Bật GPU trong Kaggle trước khi chạy worker")
    client = Client(secret("DEMO_BROKER_URL"), secret("DEMO_WORKER_TOKEN"))
    backbones = ["metaclip2"]
    worker = "kaggle-" + uuid.uuid4().hex[:8]
    state = {
        "worker": worker,
        "state": "loading",
        "backbones": list(backbones),
        "message": "Đang nạp backbone và prototype",
    }
    current, lock, stop = {}, threading.RLock(), threading.Event()

    def heartbeat():
        while not stop.is_set():
            try:
                with lock:
                    snapshot, job = dict(state), dict(current)
                client.post("/worker/heartbeat", snapshot)
                if job:
                    client.post("/worker/update", {**job, "update": {}})
            except (OSError, ValueError):
                pass  # Main loop reports connectivity failures, never credentials.
            stop.wait(10)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        prompt_bank = read_json(bank)
        validate_bank(prompt_bank)
        encoder = MetaCLIPEncoder(read_json(runtime_lock), device="cuda")
        prototypes = {}
        for name in ["image", "title"]:
            encoded = [
                encoder.encode_texts([p[name] for p in cls["pairs"]]) for cls in prompt_bank["classes"]
            ]
            prototypes[name] = np.stack(encoded)
        service = InferenceService()
        service.encoder, service.head, service.zero = encoder, FrozenPromptHead(prototypes), True
        service.mode = "live_inference"
        service.metadata = dict(
            regime="zero_shot",
            method_version="native-demo-fixed-v1",
            bank_sha256=digest(prompt_bank),
            notice="Native prompt demo. No cached-feature or final-runner metric parity claimed.",
        )
        services = {}
        few = None
        if bundle:
            from pathlib import Path

            if (Path(bundle) / "serving-manifest.json").is_file():
                from .serving import load_services

                services = load_services(bundle, encoder)
            else:
                few = InferenceService(bundle=bundle, encoder=encoder)
        engine = Engine(service, few, services=services)
        state.update(
            state="ready",
            message="GPU sẵn sàng",
            capabilities={
                "tasks": ["2way", "6way"],
                "methods": ["clip_image_title"] + list(services) + (["fewshot_flat"] if few else []),
                "method_tasks": {
                    "clip_image_title": ["2way", "6way"],
                    **{method: item.metadata["tasks"] for method, item in services.items()},
                    **({"fewshot_flat": ["6way"]} if few else {}),
                },
                "regime": "complete_serving" if services else "native_zero_shot",
                "explanations": True,
                "explanation_limits": {"spans": 8, "automatic_spans": 24, "evaluations": 89, "seconds": 120, "grid_size": 6, "grid_sizes": [4, 6, 8]},
                "bank_sha256": digest(prompt_bank),
            },
        )
        deadline = time.monotonic() + max_seconds
        print("Worker sẵn sàng; model chỉ được nạp trên Kaggle.", flush=True)
        while time.monotonic() < deadline:
            try:
                response = client.post("/worker/claim", {"worker": worker})
                job = response["job"]
                if not job:
                    stop.wait(2)
                    continue
                identity = {k: job[k] for k in ("id", "lease")}
                with lock:
                    current.update(identity)
                    state.update(state="busy", message="Đang phân loại")

                def emit(update, identity=identity):
                    # Repeat updates are idempotent; transient disconnect must not discard results.
                    for attempt in range(3):
                        try:
                            return client.post("/worker/update", {**identity, "update": update})
                        except HTTPError:
                            raise
                        except (URLError, TimeoutError):
                            if attempt == 2:
                                raise
                            stop.wait(2)

                try:
                    emit(engine.run(job["payload"], emit))
                except HTTPError as exc:
                    print(f"Yêu cầu đã hủy/hết lease hoặc gateway từ chối: HTTP {exc.code}", flush=True)
                except Exception as exc:
                    try:
                        emit({"status": "failed", "message": f"Lỗi worker: {type(exc).__name__}"})
                    except OSError:
                        pass
                finally:
                    with lock:
                        current.clear()
                        state.update(state="ready", message="GPU sẵn sàng")
            except (OSError, ValueError, KeyError) as exc:
                print(f"Chưa kết nối gateway ({type(exc).__name__}); thử lại sau 5 giây.", flush=True)
                stop.wait(5)
    finally:
        stop.set()
        thread.join(timeout=25)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-lock", required=True)
    parser.add_argument("--bank", required=True)
    parser.add_argument("--bundle")
    parser.add_argument("--max-seconds", type=int, default=14400)
    args = parser.parse_args()
    run(args.runtime_lock, args.bank, args.bundle, args.max_seconds)
