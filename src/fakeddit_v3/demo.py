"""Loopback-only image/title demo with explicit live, synthetic and replay modes."""

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from .common import digest, file_hash, read_json, safe_path
from .dataset import normalize_title
from .encoding import MetaCLIPEncoder, SyntheticEncoder, validate_training_runtime
from .evidence import explain
from .models import HeadModel, load_head
from .output import prediction_record, validate_record
from .protocol import verify_lock


class InferenceService:
    def __init__(self, *, bundle=None, synthetic=False, zero_config=None):
        if sum(bool(v) for v in [bundle, synthetic, zero_config]) > 1:
            raise ValueError("Choose live or synthetic, never both")
        self.lock = threading.Lock()
        self.encoder = None
        self.mode = None
        self.calibration = {}
        self.metadata = {}
        self.zero = False
        if synthetic:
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
            verify_lock(lock)
            required = [
                bundle / "runtime-lock.json",
                bundle / "calibration.json",
                bundle / "head/model.json",
                bundle / "head/weights.npz",
                bundle / "head/checksums.json",
            ]
            if any(str(p) not in lock["artifacts"] for p in required):
                raise ValueError("Bundle not covered by seal")
            self.encoder = MetaCLIPEncoder(read_json(bundle / "runtime-lock.json"))
            self.head = load_head(bundle / "head")
            self.calibration = read_json(bundle / "calibration.json")
            model_metadata = read_json(bundle / "head/model.json")["metadata"]
            training_dependencies = model_metadata.get("training_dependencies")
            if training_dependencies:
                validate_training_runtime(
                    training_dependencies, self.encoder.metadata.get("dependencies", {})
                )
            identity = model_metadata.get("identity", {})
            calibration_identity = self.calibration.get("classifier_identity") or {}
            if (
                self.encoder.metadata.get("execution_mode") != "live_inference"
                or identity.get("backbone") != digest(self.encoder.metadata)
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
        language = payload.get("language", "und")
        task = payload.get("task", "6way")
        if task not in {"2way", "6way"} or (task == "2way" and not self.zero):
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
                    evidence = explain(
                        pair,
                        image,
                        title,
                        language,
                        spans=payload.get("spans"),
                        protected_spans=payload.get("protected_spans", ()),
                        rules=self.calibration.get("evidence_rules"),
                        budget=49,
                        seconds=10.0,
                    )
            contributions = None
            if result["alpha"] is not None:
                contributions = (result["alpha"] * result["branches"][:, result["logits"].argmax()]).tolist()
            display = BytesIO()
            image.save(display, format="PNG")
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


def make_server(service, port=8765):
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
            expected = f"127.0.0.1:{self.server.server_port}"
            return (
                self.headers.get("Host") == expected
                and self.headers.get("Origin", f"http://{expected}") == f"http://{expected}"
            )

        def do_GET(self):
            if not self.allowed():
                self.send(403, "{}")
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
                            tasks=["2way", "6way"] if service.zero else ["6way"],
                        )
                    ),
                )
                return
            names = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
            if self.path not in names:
                self.send(404, "{}")
                return
            suffix = self.path.rsplit(".", 1)[-1]
            kind = {"js": "text/javascript", "css": "text/css"}.get(suffix, "text/html; charset=utf-8")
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
                if self.path == "/infer":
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

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
