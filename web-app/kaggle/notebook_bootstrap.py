"""Appended to a private notebook with an ephemeral, one-use bootstrap grant."""

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

configuration = globals().get("configuration")
if not isinstance(configuration, dict):
    raise RuntimeError("This bootstrap must be launched by the web backend")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OSError("Gateway redirect refused")


opener = urllib.request.build_opener(NoRedirect)


def post(path, value, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        configuration["origin"] + path, data=json.dumps(value).encode(), headers=headers
    )
    with opener.open(request, timeout=20) as response:
        return json.load(response)


grant = post("/worker/bootstrap", {"run": configuration["run"], "code": configuration.pop("code")})
worker_token = grant.pop("token")
root = pathlib.Path("/tmp/fakeddit-cloud-worker")
root.mkdir(exist_ok=True)
child = None
stop = threading.Event()
child_lock = threading.RLock()
last_contact = time.monotonic()
deadline = last_contact + min(grant["max_seconds"], 14400)


def terminate_child():
    import signal

    with child_lock:
        process = child
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        except ProcessLookupError:
            pass


def supervise():
    global last_contact
    while not stop.wait(10):
        try:
            response = post("/worker/control", {}, worker_token)
            last_contact = time.monotonic()
            if response["stop"]:
                stop.set()
        except Exception:
            if time.monotonic() - last_contact >= 90:
                stop.set()
        if time.monotonic() >= deadline:
            stop.set()
        if stop.is_set():
            terminate_child()
            return


threading.Thread(target=supervise, daemon=True).start()
failed = False
try:
    request = urllib.request.Request(
        configuration["origin"] + "/worker/runtime", headers={"Authorization": "Bearer " + worker_token}
    )
    archive = root / "runtime.zip"
    with opener.open(request, timeout=30) as response:
        data = response.read(5 * 1024 * 1024)
        expected = response.headers.get("X-Content-SHA256", "")
    if not expected or hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("Runtime checksum mismatch")
    archive.write_bytes(data)
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            if not (root / item.filename).resolve().is_relative_to(root.resolve()):
                raise RuntimeError("Unsafe runtime archive")
        bundle.extractall(root)
    env = dict(
        os.environ,
        DEMO_BROKER_URL=configuration["origin"],
        DEMO_WORKER_TOKEN=worker_token,
        DEMO_FEWSHOT_BUNDLE=configuration.get("fewshot_bundle") or "",
    )
    with child_lock:
        if not stop.is_set():
            child = subprocess.Popen(
                [sys.executable, str(root / "run_worker.py")], cwd=root, env=env, start_new_session=True
            )
    while child is not None and child.poll() is None and not stop.wait(1):
        pass
    if child is not None and not stop.is_set() and child.returncode:
        raise RuntimeError("Worker process failed; inspect private notebook logs")
except Exception:
    failed = True
    raise RuntimeError("Worker khởi động lỗi; kiểm tra cấu hình và tài nguyên notebook riêng tư") from None
finally:
    stop.set()
    terminate_child()
    try:
        post("/worker/heartbeat", {"state": "failed" if failed else "stopped"}, worker_token)
    except Exception:
        pass
    archive = root / "runtime.zip"
    if archive.exists():
        archive.unlink()
    print("Worker đã dừng; không còn dùng GPU cho phiên web này.", flush=True)
