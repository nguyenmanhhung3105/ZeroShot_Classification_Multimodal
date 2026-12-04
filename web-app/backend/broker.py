"""Per-tab sessions, single GPU launch and persistent leased jobs."""

import copy
import hashlib
import hmac
import secrets
import time
import uuid


class Problem(Exception):
    def __init__(self, message, status=400):
        self.message, self.status = message, status
        super().__init__(message)


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()


class Broker:
    SESSION_TTL = 90
    IDLE_GRACE = 30
    START_TIMEOUT = 1200
    MAX_RUNTIME = 14400
    HEARTBEAT_TTL = 40
    JOB_LEASE = 120

    def __init__(self, repository, launcher, signing_key, *, clock=time.time, max_starts_day=3):
        self.repo, self.launcher, self.key = repository, launcher, signing_key
        self.clock, self.max_starts_day = clock, max_starts_day

    def _base(self):
        return dict(phase="disconnected", sessions={}, queue=[], starts={}, worker={}, run=None)

    def _control(self, change):
        return self.repo.mutate("control", self._base(), change)

    def _prune(self, state):
        now = self.clock()
        state["sessions"] = {k: v for k, v in state["sessions"].items() if now - v["seen"] < self.SESSION_TTL}
        if state["sessions"]:
            state["idle_since"] = None
        elif state.get("idle_since") is None:
            # Use last session expiry, not the time of this request, after an abrupt close.
            state["idle_since"] = min(now, state.get("last_seen", now) + self.SESSION_TTL)
        run = state.get("run")
        if not run:
            return
        if now - run["started"] > self.MAX_RUNTIME:
            state["phase"] = "stopping"
        elif (
            state["phase"] in ("starting", "queued", "preparing", "loading")
            and now - run["started"] > self.START_TIMEOUT
        ):
            state["phase"] = "failed"
            state["error"] = (
                "Kaggle chưa sẵn sàng trong thời gian chờ. Kiểm tra hạn mức GPU và log notebook ở trang quản trị."
            )
        if state["phase"] in ("ready", "busy") and now - state["worker"].get("seen", 0) > self.HEARTBEAT_TTL:
            state["phase"] = "lost"
        if state["phase"] == "lost" and now - state["worker"].get("seen", 0) > 180:
            state["phase"] = "disconnected"
        if state["phase"] == "stopping" and now - state.get("stop_seen", run["started"]) > 90:
            state["phase"] = "disconnected"

    def _session(self, state, token, touch=False):
        sid = fingerprint(token or "")
        session = state["sessions"].get(sid)
        if not session or self.clock() - session["seen"] >= self.SESSION_TTL:
            raise Problem("Phiên đã ngắt. Bấm Kết nối để tiếp tục.", 401)
        if touch:
            session["seen"] = self.clock()
            state["last_seen"] = self.clock()
            state["idle_since"] = None
        return sid, session

    def _worker_token(self, run_id):
        return hmac.new(self.key.encode(), ("worker:" + run_id).encode(), hashlib.sha256).hexdigest()

    def _worker(self, state, auth):
        run = state.get("run")
        if (
            not run
            or not isinstance(auth, str)
            or not hmac.compare_digest(auth, self._worker_token(run["id"]))
        ):
            raise Problem("Worker không được cấp quyền.", 401)
        return run

    def _public(self, state):
        worker = state.get("worker", {})
        phase = state["phase"]
        return dict(
            phase=phase,
            online=phase in ("ready", "busy"),
            state=phase,
            message=state.get("error", "")
            if phase == "failed"
            else {
                "disconnected": "Chưa kết nối",
                "starting": "Đang gửi yêu cầu chạy notebook",
                "queued": "Đang chờ Kaggle khởi động notebook",
                "loading": "Đang tải mô hình",
                "preparing": "Notebook đã chạy; đang chuẩn bị runtime và mô hình",
                "ready": "GPU sẵn sàng",
                "busy": "GPU đang xử lý",
                "stopping": "Đang ngắt worker",
                "lost": "Mất tín hiệu worker; hãy kết nối lại sau khi phiên cũ dừng",
            }.get(phase, "Đang chờ worker"),
            capabilities=copy.deepcopy(worker.get("capabilities", {})),
            poll_seconds=5,
            session_heartbeat_seconds=20,
        )

    def status(self, token, touch=False):
        def change(state):
            self._prune(state)
            if token:
                self._session(state, token, touch)
            return self._public(state)

        return self._control(change)

    def connect(self, token, ip):
        token = token or secrets.token_urlsafe(32)
        run_id, code = uuid.uuid4().hex, secrets.token_urlsafe(32)

        def change(state):
            self._prune(state)
            sid = fingerprint(token)
            if sid not in state["sessions"] and len(state["sessions"]) >= 20:
                raise Problem("Đã đủ phiên sử dụng; vui lòng thử lại sau.", 429)
            launch = state["phase"] in ("disconnected", "failed")
            if state["phase"] in ("lost", "stopping"):
                raise Problem("Worker cũ đang ngắt; vui lòng thử lại sau khoảng 90 giây.", 409)
            if launch:
                # A failed/slow launch may still have reached Kaggle: keep a cooldown.
                prior = state.get("run")
                if prior and self.clock() - prior["started"] < self.START_TIMEOUT:
                    raise Problem("Lần khởi động trước đang được xử lý; vui lòng chờ.", 409)
                day = str(int(self.clock() // 86400))
                state["starts"] = {day: state["starts"].get(day, 0)}
                if state["starts"][day] >= self.max_starts_day:
                    raise Problem("Đã đạt giới hạn khởi chạy Kaggle hôm nay.", 429)
                state["starts"][day] += 1
                state.pop("stop_seen", None)
                state.update(
                    phase="starting",
                    worker={},
                    error="",
                    queue=[],
                    run=dict(id=run_id, bootstrap=fingerprint(code), started=self.clock()),
                )
            state["sessions"].setdefault(sid, dict(seen=self.clock(), jobs=[], submitted=[]))
            state["sessions"][sid]["seen"] = self.clock()
            state["last_seen"], state["idle_since"] = self.clock(), None
            return launch

        launch = self._control(change)
        if launch:
            try:
                self.launcher.launch(run_id, code)

                def accepted(state):
                    if state.get("run", {}).get("id") == run_id and state["phase"] == "starting":
                        state["phase"] = "queued"

                self._control(accepted)
            except Exception:

                def failed(state):
                    if state.get("run", {}).get("id") == run_id and state["phase"] == "starting":
                        state.update(
                            phase="failed",
                            error="Chưa xác nhận được Kaggle nhận yêu cầu. Quản trị viên cần kiểm tra cấu hình API/hạn mức; không tự khởi chạy lặp.",
                        )

                self._control(failed)
        return {**self.status(token), "session": token}

    def disconnect(self, token):
        def change(state):
            state["sessions"].pop(fingerprint(token or ""), None)
            if not state["sessions"]:
                state["idle_since"] = self.clock()
            self._prune(state)
            return {"ok": True}

        return self._control(change)

    def bootstrap(self, run_id, code):
        def change(state):
            self._prune(state)
            run = state.get("run")
            if (
                not run
                or run["id"] != run_id
                or self.clock() - run["started"] > self.START_TIMEOUT
                or not hmac.compare_digest(run.get("bootstrap", ""), fingerprint(code))
            ):
                raise Problem("Mã khởi động không hợp lệ hoặc hết hạn.", 401)
            run.pop("bootstrap", None)
            state["phase"] = "preparing"
            return {"token": self._worker_token(run_id), "max_seconds": self.MAX_RUNTIME}

        return self._control(change)

    def control(self, auth):
        def change(state):
            self._prune(state)
            run = self._worker(state, auth)
            stop = state["phase"] in ("failed", "lost", "stopping", "disconnected")
            stop |= not state["sessions"] and self.clock() - state["idle_since"] >= self.IDLE_GRACE
            stop |= self.clock() - run["started"] >= self.MAX_RUNTIME
            if stop:
                state["phase"] = "stopping"
                state.setdefault("stop_seen", self.clock())
            return {"stop": bool(stop)}

        return self._control(change)

    def worker_heartbeat(self, auth, info):
        if info.get("state") not in ("loading", "ready", "busy", "stopped", "failed"):
            raise Problem("Trạng thái worker không hợp lệ.")

        def change(state):
            self._worker(state, auth)
            if info["state"] == "failed":
                state.update(
                    phase="failed",
                    error="Notebook không khởi tạo được worker. Quản trị viên cần kiểm tra log notebook riêng tư.",
                )
            elif info["state"] == "stopped":
                state.update(phase="disconnected", worker={})
                state["run"] = None
                state.pop("stop_seen", None)
            elif state["phase"] not in ("failed", "stopping", "disconnected", "lost"):
                state["worker"] = dict(
                    state=info["state"], seen=self.clock(), capabilities=info.get("capabilities", {})
                )
                state["phase"] = info["state"]
            return {"ok": True}

        return self._control(change)

    @staticmethod
    def public_job(job):
        return copy.deepcopy(
            {k: v for k, v in job.items() if k not in {"payload", "lease", "expires", "owner", "run"}}
        )

    def submit(self, token, payload):
        job_id = uuid.uuid4().hex

        def reserve(state):
            self._prune(state)
            sid, session = self._session(state, token)
            if state["phase"] not in ("ready", "busy"):
                raise Problem("Worker chưa sẵn sàng. Bấm Kết nối và chờ hoàn tất.", 409)
            allowed = state["worker"].get("capabilities", {}).get("methods", ["clip_image_title"])
            if any(m not in allowed for m in payload["methods"]):
                raise Problem("Worker hiện chưa nạp phương pháp đã chọn.", 409)
            recent = [t for t in session["submitted"] if self.clock() - t < 3600]
            if len(recent) >= 20 or len(state["queue"]) >= 20:
                raise Problem("Đã đạt giới hạn yêu cầu; chờ hoặc hủy yêu cầu cũ.", 429)
            session["submitted"] = recent + [self.clock()]
            session["jobs"] = (session["jobs"] + [job_id])[-20:]
            state["queue"].append(job_id)
            return sid, state["run"]["id"]

        owner, run_id = self._control(reserve)
        job = dict(
            id=job_id,
            created=self.clock(),
            status="queued",
            owner=owner,
            run=run_id,
            title=payload["title"],
            task=payload["task"],
            rows=[],
            expected=len(payload["methods"]) * len(payload.get("backbones", [1])),
            message="Đang chờ GPU Kaggle",
            payload=copy.deepcopy(payload),
        )
        self.repo.mutate("job:" + job_id, {}, lambda state: state.update(job), ttl=3600)
        return self.public_job(job)

    def _owned(self, token, identity):
        state = self.repo.read("control", self._base())
        sid, _ = self._session(state, token)
        job = self.repo.read("job:" + identity)
        if not job or job.get("owner") != sid:
            raise Problem("Không tìm thấy yêu cầu.", 404)
        return job

    def get_job(self, token, identity):
        return self.public_job(self._owned(token, identity))

    def history(self, token):
        if not token:
            return []
        state = self.repo.read("control", self._base())
        sid, session = self._session(state, token)
        jobs = [self.repo.read("job:" + i) for i in reversed(session["jobs"])]
        history = [self.public_job(job) for job in jobs if job and job.get("owner") == sid]
        for job in history:
            job["rows"] = [
                {key: value for key, value in row.items() if key != "record"} for row in job.get("rows", [])
            ]
        return history

    def cancel(self, token, identity):
        self._owned(token, identity)

        def change(job):
            if job["status"] in ("queued", "running"):
                job.update(status="cancelled", message="Đã hủy")
                job.pop("payload", None)
            return self.public_job(job)

        result = self.repo.mutate("job:" + identity, {}, change, ttl=3600)
        self._dequeue(identity)
        return result

    def _dequeue(self, identity):
        def change(state):
            state["queue"] = [i for i in state["queue"] if i != identity]

        self._control(change)

    def claim(self, auth, worker):
        if self.control(auth)["stop"]:
            return {"job": None, "stop": True}
        state = self.repo.read("control", self._base())
        run = self._worker(state, auth)
        for identity in state["queue"]:

            def change(job):
                if not job:
                    return None
                if job["owner"] not in state["sessions"] or job["run"] != run["id"]:
                    job.update(status="cancelled", message="Phiên đã ngắt")
                    job.pop("payload", None)
                    return None
                if job["status"] == "queued" or job["status"] == "running" and job["expires"] < self.clock():
                    job.update(
                        status="running",
                        lease=secrets.token_urlsafe(24),
                        expires=self.clock() + self.JOB_LEASE,
                    )
                    return copy.deepcopy({k: job[k] for k in ("id", "payload", "lease")})
                return None

            claimed = self.repo.mutate("job:" + identity, {}, change, ttl=3600)
            if claimed:
                return {"job": claimed}
            job = self.repo.read("job:" + identity)
            if not job or job.get("status") in ("complete", "failed", "cancelled"):
                self._dequeue(identity)
        return {"job": None}

    def update(self, auth, identity, lease, update):
        control = self.repo.read("control", self._base())
        run = self._worker(control, auth)

        def change(job):
            if (
                not job
                or job.get("run") != run["id"]
                or job["status"] != "running"
                or not hmac.compare_digest(job.get("lease", ""), lease)
                or job["expires"] < self.clock()
            ):
                raise Problem("Lease hết hạn hoặc yêu cầu đã hủy.", 409)
            if (
                job["owner"] not in control["sessions"]
                or self.clock() - control["sessions"][job["owner"]]["seen"] >= self.SESSION_TTL
            ):
                raise Problem("Phiên đã ngắt.", 409)
            status = update.get("status", "running")
            if status not in ("running", "complete", "failed"):
                raise Problem("Trạng thái không hợp lệ.")
            for key in ("rows", "message", "elapsed_seconds", "encoding_seconds"):
                if key in update:
                    job[key] = copy.deepcopy(update[key])
            job.update(status=status, expires=self.clock() + self.JOB_LEASE)
            if status in ("complete", "failed"):
                job.pop("payload", None)
            return self.public_job(job)

        result = self.repo.mutate("job:" + identity, {}, change, ttl=3600)
        if result["status"] in ("complete", "failed"):
            self._dequeue(identity)
        return result

    def image_chunk(self, auth, identity, lease, index):
        job = self.leased_job(auth, identity, lease)
        upload = job["payload"].get("image_upload")
        if not upload or type(index) is not int or not 0 <= index < upload["parts"]:
            raise Problem("Phần ảnh không hợp lệ.")
        part = self.repo.read(f"upload:{upload['id']}:{index}")
        if not part or part["owner"] != job["owner"]:
            raise Problem("Ảnh đã hết hạn; hãy gửi lại.", 410)
        return {"data": part["data"]}

    def leased_job(self, auth, identity, lease):
        state = self.repo.read("control", self._base())
        run = self._worker(state, auth)
        job = self.repo.read("job:" + identity)
        if (
            not job
            or job.get("run") != run["id"]
            or job.get("status") != "running"
            or not hmac.compare_digest(job.get("lease", ""), lease)
            or job.get("expires", 0) < self.clock()
        ):
            raise Problem("Không được đọc ảnh của yêu cầu này.", 403)
        return job

    def save_display(self, auth, identity, lease, digest, index, data):
        self.leased_job(auth, identity, lease)

        def save(state):
            if state and state.get("data") != data:
                raise Problem("Phần ảnh kết quả đã tồn tại.", 409)
            state["data"] = data

        self.repo.mutate(f"display:{identity}:{digest}:{index}", {}, save, ttl=3600)
        return {"ok": True}

    def get_display(self, token, identity, digest, index):
        job = self._owned(token, identity)
        refs = [
            row.get("record", {}).get("metadata", {}).get("display_image_ref", {})
            for row in job.get("rows", [])
        ]
        if not any(ref.get("sha256") == digest and 0 <= index < ref.get("parts", 0) for ref in refs):
            raise Problem("Không tìm thấy ảnh kết quả.", 404)
        value = self.repo.read(f"display:{identity}:{digest}:{index}")
        if not value:
            raise Problem("Ảnh kết quả đã hết hạn.", 410)
        return value
