"""FastAPI adapter preserving the classifier API; state lives in Redis, never process RAM."""

import hashlib
import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .broker import Broker, Problem, fingerprint

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/fakeddit_v3/web"
LANDING = ROOT / "landing"
MAX_BODY = 4 * 1024 * 1024
CHUNK_SIZE = 768 * 1024
ID = re.compile(r"^[a-f0-9]{32}$")


def create_app(broker=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def get_broker():
        nonlocal broker
        if broker is None:
            from .launcher import KaggleLauncher
            from .repository import RedisRepository

            required = (
                "UPSTASH_REDIS_REST_URL",
                "UPSTASH_REDIS_REST_TOKEN",
                "SESSION_SIGNING_KEY",
                "PUBLIC_ORIGIN",
                "KAGGLE_KERNEL_ID",
            )
            if (
                any(not os.environ.get(key) for key in required)
                or len(os.environ.get("SESSION_SIGNING_KEY", "")) < 32
            ):
                raise Problem("Backend chưa được quản trị viên cấu hình đầy đủ.", 503)
            broker = Broker(
                RedisRepository(
                    os.environ[required[0]],
                    os.environ[required[1]],
                    os.environ.get("REDIS_KEY_PREFIX", "fakeddit-web:v1:"),
                ),
                KaggleLauncher(),
                os.environ["SESSION_SIGNING_KEY"],
                max_starts_day=int(os.environ.get("MAX_KAGGLE_STARTS_PER_DAY", "3")),
            )
        return broker

    def session(request):
        token = request.headers.get("X-Web-Session", "")
        if token and not re.fullmatch(r"[A-Za-z0-9_-]{32,100}", token):
            raise Problem("Phiên không hợp lệ.", 401)
        return token or None

    def worker(request):
        value = request.headers.get("Authorization", "")
        if not value.startswith("Bearer ") or len(value) > 150:
            raise Problem("Worker không được cấp quyền.", 401)
        return value[7:]

    async def body(request):
        if request.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise Problem("Yêu cầu JSON.", 415)
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > MAX_BODY:
                raise Problem("Yêu cầu quá lớn; hãy gửi ảnh qua các phần tải lên.", 413)
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise Problem("JSON không hợp lệ.") from None
        if not isinstance(value, dict):
            raise Problem("Yêu cầu phải là JSON object.")
        return value

    @app.middleware("http")
    async def boundaries(request, call_next):
        try:
            if request.method == "POST" and not request.url.path.startswith("/worker/"):
                origin = request.headers.get("Origin")
                configured = os.environ.get("PUBLIC_ORIGIN", "").rstrip("/")
                expected = configured or str(request.base_url).rstrip("/")
                if request.headers.get("Sec-Fetch-Site") == "cross-site" or origin != expected:
                    raise Problem("Chỉ chấp nhận yêu cầu từ trang web này.", 403)
                if (
                    request.url.path != "/api/connection/disconnect"
                    and request.headers.get("X-Demo-Client") != "localhost"
                ):
                    raise Problem("Thiếu mã ứng dụng.", 403)
            response = await call_next(request)
        except Problem as exc:
            response = JSONResponse({"error": exc.message}, status_code=exc.status)
        except Exception:
            # Never reflect upstream exceptions, notebook ids, credentials or image/title payloads.
            response = JSONResponse(
                {"error": "Dịch vụ tạm thời không phản hồi. Vui lòng thử lại."}, status_code=503
            )
        if request.url.path.startswith(("/api/", "/worker/")):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response

    @app.exception_handler(Problem)
    async def problem_handler(request, exc):
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    @app.get("/api/catalog")
    def catalog_route():
        from fakeddit_v3.demo_service import catalog

        return {
            **catalog(),
            "connection_mode": "automatic",
            "poll_seconds": 5,
            "upload_chunk_size": CHUNK_SIZE,
        }

    @app.get("/api/health")
    def health(request: Request):
        return get_broker().status(session(request))

    @app.post("/api/connection")
    def connect(request: Request):
        return get_broker().connect(session(request), request.client.host if request.client else "unknown")

    @app.post("/api/connection/heartbeat")
    def heartbeat(request: Request):
        return get_broker().status(session(request), touch=True)

    @app.post("/api/connection/disconnect")
    async def disconnect(request: Request):
        value = await body(request)
        token = value.get("session")
        if not isinstance(token, str) or len(token) > 100:
            raise Problem("Phiên không hợp lệ.")
        return await run_in_threadpool(get_broker().disconnect, token)

    @app.post("/api/uploads/{upload_id}/{index}")
    async def upload(request: Request, upload_id: str, index: int):
        value = await body(request)
        return await run_in_threadpool(save_upload, request, upload_id, index, value)

    def save_upload(request, upload_id, index, value):
        if not ID.fullmatch(upload_id) or not 0 <= index < 16:
            raise Problem("Mã tải ảnh không hợp lệ.")
        b = get_broker()
        b.status(session(request))
        data = value.get("data")
        if (
            not isinstance(data, str)
            or not data
            or len(data) > CHUNK_SIZE
            or not re.fullmatch(r"[A-Za-z0-9+/=]+", data)
        ):
            raise Problem("Phần ảnh không hợp lệ.")
        token = session(request)

        def reserve(state):
            _, current = b._session(state, token)
            uploads = {
                key: seen for key, seen in current.get("uploads", {}).items() if b.clock() - seen < 1800
            }
            if upload_id not in uploads and len(uploads) >= 4:
                raise Problem("Đã đạt giới hạn tải ảnh trong phiên; vui lòng chờ.", 429)
            uploads.setdefault(upload_id, b.clock())
            current["uploads"] = uploads

        b._control(reserve)

        def save(state):
            if state and (state.get("owner") != fingerprint(token) or state.get("data") != data):
                raise Problem("Phần ảnh đã được ghi; hãy tạo lượt tải mới.", 409)
            state.update(owner=fingerprint(token), data=data)

        b.repo.mutate(f"upload:{upload_id}:{index}", {}, save, ttl=1800)
        return {"ok": True}

    @app.post("/api/jobs", status_code=201)
    async def submit(request: Request):
        value = await body(request)
        return await run_in_threadpool(submit_job, request, value)

    def submit_job(request, value):
        b = get_broker()
        b.status(session(request))
        upload = value.pop("image_upload", None)
        if upload is not None:
            if (
                not isinstance(upload, dict)
                or not ID.fullmatch(str(upload.get("id", "")))
                or type(upload.get("parts")) is not int
                or not 1 <= upload["parts"] <= 16
            ):
                raise Problem("Thông tin ảnh không hợp lệ.")
            chunks = [b.repo.read(f"upload:{upload['id']}:{i}") for i in range(upload["parts"])]
            if any(not chunk or chunk.get("owner") != fingerprint(session(request)) for chunk in chunks):
                raise Problem("Ảnh không tồn tại hoặc đã hết hạn.", 410)
            value["image"] = "".join(chunk["data"] for chunk in chunks)
        from fakeddit_v3.demo_service import validate_request

        try:
            payload = validate_request(value)
        except (ValueError, TypeError, KeyError) as exc:
            raise Problem(str(exc)) from None
        if upload:
            payload.pop("image")
            payload["image_upload"] = {"id": upload["id"], "parts": upload["parts"]}
        return b.submit(session(request), payload)

    @app.get("/api/jobs")
    def history(request: Request):
        return get_broker().history(session(request))

    @app.get("/api/jobs/{identity}")
    def job(request: Request, identity: str):
        if not ID.fullmatch(identity):
            raise Problem("Không tìm thấy yêu cầu.", 404)
        return get_broker().get_job(session(request), identity)

    @app.get("/api/jobs/{identity}/display/{digest}/{index}")
    def display(request: Request, identity: str, digest: str, index: int):
        if not ID.fullmatch(identity) or not re.fullmatch(r"[a-f0-9]{64}", digest) or not 0 <= index < 16:
            raise Problem("Không tìm thấy ảnh kết quả.", 404)
        return get_broker().get_display(session(request), identity, digest, index)

    @app.post("/api/jobs/{identity}/cancel")
    def cancel(request: Request, identity: str):
        if not ID.fullmatch(identity):
            raise Problem("Không tìm thấy yêu cầu.", 404)
        return get_broker().cancel(session(request), identity)

    @app.post("/worker/{operation}")
    async def worker_route(request: Request, operation: str):
        value = await body(request)
        return await run_in_threadpool(worker_command, request, operation, value)

    def worker_command(request, operation, value):
        b = get_broker()
        if operation == "bootstrap":
            if not all(isinstance(value.get(k), str) and len(value[k]) < 150 for k in ("run", "code")):
                raise Problem("Mã khởi động không hợp lệ.", 401)
            return b.bootstrap(value["run"], value["code"])
        auth = worker(request)
        if operation == "control":
            return b.control(auth)
        if operation == "heartbeat":
            return b.worker_heartbeat(auth, value)
        if operation == "claim":
            return b.claim(auth, "kaggle-worker")
        if operation in ("update", "image", "display"):
            if not ID.fullmatch(str(value.get("id", ""))) or not isinstance(value.get("lease"), str):
                raise Problem("Yêu cầu worker không hợp lệ.")
            if operation == "image":
                return b.image_chunk(auth, value["id"], value["lease"], value.get("part"))
            if operation == "display":
                if (
                    not re.fullmatch(r"[a-f0-9]{64}", str(value.get("digest", "")))
                    or type(value.get("part")) is not int
                    or not 0 <= value["part"] < 16
                    or not isinstance(value.get("data"), str)
                    or len(value["data"]) > CHUNK_SIZE
                ):
                    raise Problem("Phần ảnh kết quả không hợp lệ.")
                return b.save_display(
                    auth, value["id"], value["lease"], value["digest"], value["part"], value["data"]
                )
            if not isinstance(value.get("update"), dict):
                raise Problem("Cập nhật không hợp lệ.")
            return b.update(auth, value["id"], value["lease"], value["update"])
        raise Problem("Không tìm thấy API.", 404)

    @app.get("/worker/runtime")
    def runtime(request: Request):
        b = get_broker()
        if b.control(worker(request))["stop"]:
            raise Problem("Phiên đã ngắt.", 409)
        path = ROOT / "kaggle/runtime.zip"
        manifest = json.loads((ROOT / "kaggle/runtime-manifest.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise Problem("Runtime không khớp checksum.", 503)
        return FileResponse(
            path, media_type="application/zip", headers={"X-Content-SHA256": manifest["sha256"]}
        )

    @app.get("/api/experiments")
    @app.get("/api/experiments/{identity}")
    def experiments(identity: str = None):
        index = json.loads((ASSETS / "experiment-results.json").read_text())
        if identity is None:
            return index
        entry = next((row for row in index["runs"] if row["id"] == identity), None)
        if not entry:
            raise Problem("Không tìm thấy kết quả.", 404)
        data = (ASSETS / f"experiment-{identity}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise Problem("Snapshot không khớp checksum.", 503)
        return json.loads(data)

    @app.get("/{path:path}")
    def static(path: str):
        if path.startswith(("api/", "worker/")):
            raise Problem("Không tìm thấy API.", 404)
        if path == "config.js":
            from fastapi.responses import Response

            return Response('window.DEMO_URL = "/classifier";', media_type="application/javascript")
        if path in ("classifier", "classifier/"):
            return FileResponse(ASSETS / "index.html")
        if not path:
            return FileResponse(LANDING / "index.html")
        if path == "favicon.ico":
            path = "favicon.svg"
        # Explicit asset roots only; never serve repo config, notebook or backend code.
        for folder in (ASSETS, LANDING):
            target = (folder / path).resolve()
            if (
                target.is_relative_to(folder.resolve())
                and target.is_file()
                and target.suffix in {".html", ".js", ".css", ".json", ".jpg", ".svg", ".woff2", ".txt"}
            ):
                return FileResponse(target)
        raise Problem("Không tìm thấy trang.", 404)

    return app
