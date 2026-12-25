"""Loopback-only image/title demo with explicit live, synthetic and replay modes."""

import base64
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
from urllib.parse import urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError

from .common import digest, file_hash, read_json, safe_path
from .dataset import normalize_title
from .encoding import MetaCLIPEncoder, SyntheticEncoder, validate_training_runtime
from .models import HeadModel, load_head
from .occlusion import explain_occlusion
from .output import prediction_record, validate_record
from .protocol import verify_lock


class InferenceService:
    def __init__(self, *, bundle=None, synthetic=False, zero_config=None, demo_cases=None, encoder=None):
        if encoder is not None and not bundle:
            raise ValueError("Shared encoder requires a sealed bundle")
        if sum(bool(v) for v in [bundle, synthetic, zero_config, demo_cases]) > 1:
            raise ValueError("Choose live or synthetic, never both")
        self.lock = threading.Lock()
        self.encoder = None
        self.mode = None
        self.calibration = {}
        self.metadata = {}
        self.zero = False
        self.saved_cases = []
        if demo_cases:
            cases = read_json(safe_path(demo_cases))
            self.saved_cases = cases["samples"] + cases.get("binary_samples", [])
            for case in self.saved_cases:
                validate_record(case["record"])
                if case["record"]["execution_mode"] != "saved_result":
                    raise ValueError("Only recorded results are permitted")
            self.mode = "saved_examples"
            self.metadata = {
                "regime": "recorded_demo",
                "tasks": sorted({case["record"]["task"] for case in self.saved_cases}),
            }
        elif synthetic:
            import torch

            with torch.random.fork_rng():
                torch.manual_seed(11)
                self.head = HeadModel(8, "gated").eval()
            self.encoder = SyntheticEncoder()
            self.mode = "synthetic_demo"
            self.metadata = {"notice": "UNTRAINED SYNTHETIC MODEL — NOT FAKEDDIT RESULTS"}
        elif zero_config:
            from .zero_demo import load_zero

            self.encoder, self.head, self.metadata = load_zero(zero_config)
            self.zero = True
            self.mode = "live_inference"
        elif bundle:
            bundle = safe_path(bundle)
            lock = read_json(bundle / "protocol.json")
            portable = lock.get("portable_paths", False)
            verify_lock(lock, base_dir=bundle if portable else None)
            required = [
                bundle / "runtime-lock.json",
                bundle / "calibration.json",
                bundle / "head/model.json",
                bundle / "head/weights.npz",
                bundle / "head/checksums.json",
            ]
            if any(
                (str(p.relative_to(bundle)) if portable else str(p)) not in lock["artifacts"]
                for p in required
            ):
                raise ValueError("Bundle not covered by seal")
            source_runtime = read_json(bundle / "runtime-lock.json")
            self.encoder = encoder or MetaCLIPEncoder(source_runtime)
            self.head = load_head(bundle / "head")
            self.calibration = read_json(bundle / "calibration.json")
            model_metadata = read_json(bundle / "head/model.json")["metadata"]
            training_dependencies = model_metadata.get("training_dependencies")
            if training_dependencies:
                validate_training_runtime(
                    training_dependencies, self.encoder.metadata.get("dependencies", {})
                )
            identity = model_metadata.get("identity", {})
            encoder_identity = digest(self.encoder.metadata)
            if encoder is not None:
                # Preserve the sealed source identity; relocation changes paths/device only.
                from .encoding import ARCH, TOKENIZER

                source_metadata = dict(
                    source_runtime,
                    architecture=ARCH,
                    tokenizer=TOKENIZER,
                    execution_mode="live_inference",
                    device="cpu",
                )
                encoder_identity = digest(source_metadata)
                invariant_fields = (
                    "checkpoint_sha256",
                    "tokenizer_files",
                    "revision",
                    "model_config_sha256",
                    "preprocessing",
                    "context_length",
                    "dtype",
                )
                if any(
                    source_runtime.get(key) is None or source_runtime[key] != encoder.metadata.get(key)
                    for key in invariant_fields
                ):
                    raise ValueError("Bundle/runtime encoder mismatch")
                validate_training_runtime(source_runtime["dependencies"], encoder.metadata["dependencies"])
            calibration_identity = self.calibration.get("classifier_identity") or {}
            if (
                self.encoder.metadata.get("execution_mode") != "live_inference"
                or identity.get("backbone") != encoder_identity
                or calibration_identity.get("weights_sha256") != file_hash(bundle / "head/weights.npz")
                or calibration_identity.get("model_sha256") != file_hash(bundle / "head/model.json")
                or calibration_identity.get("cohort") != identity.get("cohort")
            ):
                raise ValueError("Live bundle classifier/calibration/encoder identity mismatch")
            self.mode = "live_inference"
            self.metadata = {
                "protocol_fingerprint": lock["fingerprint"],
                "method_version": read_json(bundle / "head/model.json")["metadata"].get("method_version"),
                "training_runtime_checked": bool(training_dependencies),
            }

    def pair(self, image, text, task="6way"):
        v = self.encoder.encode_images([image])
        t = self.encoder.encode_texts([normalize_title(text)])
        result = self.head.predict(v, t, task) if self.zero else self.head.predict(v, t)
        return {k: value[0] if value is not None else None for k, value in result.items()}

    def infer(self, payload):
        if self.saved_cases:
            import hashlib

            raw = base64.b64decode(payload.get("image", ""), validate=True)
            for case in self.saved_cases:
                record = case["record"]
                if (
                    hashlib.sha256(raw).hexdigest() == record["metadata"]["image_sha256"]
                    and payload.get("title") == case["title"]
                    and payload.get("task", "6way") == record["task"]
                ):
                    if payload.get("explain"):
                        raise ValueError("Saved examples have no new occlusion measurements")
                    return replay(record)
            raise ValueError(
                "Cặp ảnh–tiêu đề và task không thuộc bộ mẫu đã lưu. Nạp mô hình thật để dự đoán đầu vào mới."
            )
        language = payload.get("language", "und")
        task = payload.get("task", "6way")
        if task not in self.metadata.get("tasks", ["2way", "6way"] if self.zero else ["6way"]):
            raise ValueError("Task is not supported by the loaded method")

        def record(logits, **kwargs):
            return prediction_record(logits, task=task, **kwargs)

        def pair(image, title):
            return self.pair(image, title, task)

        if self.encoder is None:
            raise ValueError("Replay-only mode; no model loaded")
        title = payload.get("title", "")
        if not isinstance(title, str) or not title.strip():
            return record(
                None,
                language=language,
                reason="EMPTY_TITLE",
                execution_mode=self.mode,
                method_version=self.metadata.get("method_version"),
            )
        if len(title) > 20000:
            raise ValueError("Title too long")
        try:
            raw = base64.b64decode(payload.get("image", ""), validate=True)
            if not raw:
                return record(
                    None,
                    language=language,
                    reason="MISSING_IMAGE",
                    execution_mode=self.mode,
                    method_version=self.metadata.get("method_version"),
                )
            with Image.open(BytesIO(raw)) as source:
                if source.width * source.height > 10_000_000:
                    raise ValueError("Image exceeds demo pixel budget")
                source.load()
                # Use one upright raster for encoding, occlusion, display and replay.
                # exif_transpose removes orientation, preventing browser/encoder double rotation.
                with ImageOps.exif_transpose(source) as oriented:
                    image = oriented.convert("RGB")
        except (ValueError, UnidentifiedImageError, OSError):
            return record(
                None,
                language=language,
                reason="INVALID_IMAGE",
                execution_mode=self.mode,
                method_version=self.metadata.get("method_version"),
            )
        try:
            with self.lock:
                try:
                    result = pair(image, title)
                except ValueError as error:
                    if str(error) in ["TEXT_CONTEXT_EXCEEDED", "EMPTY_TITLE"]:
                        return record(
                            None,
                            language=language,
                            reason=str(error),
                            execution_mode=self.mode,
                            method_version=self.metadata.get("method_version"),
                        )
                    raise
                evidence = None
                if payload.get("explain"):
                    evidence = explain_occlusion(
                        pair, image, title, result,
                        grid=payload.get("occlusion_grid", 6),
                        group_size=payload.get("text_group_size", 1),
                        spans=payload.get("spans", ()),
                        protected_spans=payload.get("protected_spans", ()),
                        seconds=min(120.0, float(payload.get("explanation_seconds", 120.0))),
                    )
                    if result.get("feature_scores") is not None:
                        evidence["feature_scores"] = result["feature_scores"]
            contributions = None
            if result["alpha"] is not None:
                contributions = (result["alpha"] * result["branches"][:, result["logits"].argmax()]).tolist()
            display = BytesIO()
            display_max_side = payload.get("display_max_side")
            if display_max_side is not None:
                if type(display_max_side) is not int or not 64 <= display_max_side <= 2048:
                    raise ValueError("Invalid display image budget")
                with image.copy() as thumbnail:
                    thumbnail.thumbnail((display_max_side, display_max_side))
                    thumbnail.save(display, format="PNG")
                    display_size = list(thumbnail.size)
            else:
                image.save(display, format="PNG")
                display_size = list(image.size)
            calibration = self.calibration
            return record(
                result["logits"],
                method_version=self.metadata.get("method_version"),
                language=language,
                temperature=calibration.get("temperature")
                if calibration.get("status") == "calibrated"
                else None,
                threshold=calibration.get("review", {}).get("threshold"),
                calibrated_languages=calibration.get("validated_languages", []),
                evidence=evidence,
                execution_mode=self.mode,
                branch_contributions=contributions,
                metadata={
                    **self.metadata,
                    "image_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                    "text_sha256": digest(title),
                    "title": title,
                    "image_size": list(image.size),
                    "display_image_size": display_size,
                    "evidence_coordinate_system": "upright_image_pixels",
                    "encoder": self.encoder.metadata,
                    "display_image": "data:image/png;base64," + base64.b64encode(display.getvalue()).decode(),
                },
            )
        finally:
            image.close()


def replay(record):
    validate_record(record)
    result = {
        **record,
        "execution_mode": "saved_result",
        "metadata": {
            **record["metadata"],
            "source_execution_mode": record["metadata"].get(
                "source_execution_mode", record["execution_mode"]
            ),
        },
    }
    validate_record(result)
    return result


def make_server(service, port=8765, *, host="127.0.0.1", public_origin=None):
    if host not in {"127.0.0.1", "0.0.0.0"}:
        raise ValueError("Unsupported bind address")
    if host == "0.0.0.0" and not public_origin:
        raise ValueError("Container binding requires an explicit public origin")
    if public_origin:
        origin = urlsplit(public_origin)
        if (
            origin.scheme != "http"
            or not origin.hostname
            or origin.username
            or origin.password
            or origin.path
            or origin.query
            or origin.fragment
        ):
            raise ValueError("A plain HTTP origin is required")
        if origin.port == 0:
            raise ValueError("Invalid public port")

    # The local model/replay server and the optional worker gateway share one UI.
    jobs = {}
    method = "recorded_result" if service.saved_cases else "native_model"
    task_choices = service.metadata.get("tasks", ["2way", "6way"] if service.zero else ["6way"])
    ui_catalog = {
        "backbones": {"metaclip2": "MetaCLIP2 · kết quả đã lưu" if service.saved_cases else "MetaCLIP2"},
        "methods": [{
            "id": method,
            "name": "Đối chiếu kết quả đã lưu" if service.saved_cases else "Mô hình đã nạp",
            "modality": "image_title", "pipeline": "single",
        }],
        "tasks": task_choices,
        "execution_mode": service.mode or "replay_only",
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass  # Do not log uploaded text/images.

        def send(self, status, body, kind="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            expected_origin = public_origin or f"http://127.0.0.1:{self.server.server_port}"
            expected = urlsplit(expected_origin).netloc
            return (
                self.headers.get("Host") == expected
                and self.headers.get("Origin", expected_origin) == expected_origin
            )

        def do_GET(self):
            if not self.allowed():
                self.send(403, "{}")
                return
            if self.path == "/api/catalog":
                self.send(200, json.dumps(ui_catalog, ensure_ascii=False))
                return
            if self.path == "/api/health":
                self.send(200, json.dumps({
                    "online": True, "state": "ready", "mode": service.mode,
                    "message": "Kết quả đã lưu · không chạy mô hình mới" if service.saved_cases
                    else "Mô hình local đã nạp" if service.encoder else "Chỉ xem lại kết quả",
                }, ensure_ascii=False))
                return
            if self.path == "/api/jobs":
                self.send(200, json.dumps(list(reversed(list(jobs.values()))), ensure_ascii=False))
                return
            if self.path.startswith("/api/jobs/"):
                job = jobs.get(self.path.removeprefix("/api/jobs/"))
                self.send(200 if job else 404, json.dumps(job or {} , ensure_ascii=False))
                return
            if self.path == "/status":
                self.send(
                    200,
                    json.dumps(
                        dict(
                            mode=service.mode or "replay_only",
                            regime=service.metadata.get(
                                "regime", "few_shot" if service.encoder else "replay"
                            ),
                            tasks=service.metadata.get(
                                "tasks",
                                (["2way", "6way"] if service.zero else ["6way"]) if service.encoder else [],
                            ),
                            method_version=service.metadata.get("method_version"),
                        )
                    ),
                )
                return
            names = {
                "/": "index.html",
                "/app.js": "app.js",
                "/evidence-ui.js": "evidence-ui.js",
                "/style.css": "style.css",
                "/simulations.js": "simulations.js",
                "/simulations.css": "simulations.css",
                "/simulations-recipes.js": "simulations-recipes.js",
                "/simulations-stage.js": "simulations-stage.js",
                "/simulations-sample.jpg": "simulations-sample.jpg",
                "/analytics.js": "analytics.js",
                "/favicon.svg": "favicon.svg",
                "/experiments.json": "experiments.json",
                "/demo-cases.json": "demo-cases.json",
            }
            if self.path not in names:
                self.send(404, "{}")
                return
            suffix = self.path.rsplit(".", 1)[-1]
            kind = {"js": "text/javascript", "css": "text/css", "json": "application/json",
                    "jpg": "image/jpeg", "svg": "image/svg+xml"}.get(
                suffix, "text/html; charset=utf-8"
            )
            self.send(200, files("fakeddit_v3").joinpath("web", names[self.path]).read_bytes(), kind)

        def do_POST(self):
            if not self.allowed():
                self.send(403, "{}")
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 8_000_000:
                    raise ValueError("Request too large/empty")
                payload = json.loads(self.rfile.read(n))
                if not isinstance(payload, dict):
                    raise ValueError("JSON object required")
                if self.path == "/api/jobs":
                    if (payload.get("methods") != [method]
                            or payload.get("backbones") != ["metaclip2"]
                            or payload.get("pipeline") != "single"
                            or payload.get("task") not in task_choices):
                        raise ValueError("Chọn phương pháp và task được hỗ trợ bởi phiên hiện tại")
                    started = time.monotonic()
                    record = service.infer(payload)
                    elapsed = time.monotonic() - started
                    scores = record.get("calibrated_scores") or record.get("raw_scores") or []
                    predicted = record.get("predicted_label")
                    identity = uuid.uuid4().hex
                    result = {
                        "id": identity, "created": time.time(), "status": "complete",
                        "title": payload["title"], "task": payload["task"], "expected": 1,
                        "message": "Kết quả đã lưu · không chạy mô hình mới" if service.saved_cases
                        else "Đã chạy mô hình local", "elapsed_seconds": elapsed,
                        "record": record,
                        "rows": [{
                            "method": method, "name": ui_catalog["methods"][0]["name"],
                            "backbone": "metaclip2", "modality": "image_title", "pipeline": "single",
                            "status": "complete", "predicted": record.get("predicted_name"),
                            "score": scores[predicted] if predicted is not None and scores else None,
                            "scores": dict(zip(record["labels"], scores, strict=True)),
                            "seconds": elapsed,
                            "note": "Đối chiếu dữ liệu đã lưu, không đo lại thời gian inference."
                            if service.saved_cases else "Điểm mô hình; xem trạng thái calibration trong JSON.",
                        }],
                    }
                    if len(jobs) >= 10:
                        del jobs[next(iter(jobs))]
                    jobs[identity] = result
                elif self.path == "/infer":
                    result = service.infer(payload)
                elif self.path == "/replay":
                    result = replay(payload)
                else:
                    self.send(404, "{}")
                    return
                self.send(200, json.dumps(result, ensure_ascii=False, allow_nan=False))
            except (ValueError, TypeError, KeyError) as error:
                self.send(400, json.dumps({"error": str(error)}))
            except Exception:
                self.send(500, json.dumps({"error": "INTERNAL_ERROR"}))

    return ThreadingHTTPServer((host, port), Handler)
