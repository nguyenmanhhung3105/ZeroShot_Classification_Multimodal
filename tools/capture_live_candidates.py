"""Upload prior-run candidate images/titles through the real UI; capture new correct predictions.

At most 32 prepared candidates, sequentially. Stop once each class/method has one
correct native prediction, or the candidate list is exhausted. Failed predictions
stay in JSON/CSV; no screenshots are made for mismatches. No model/label changes.
"""

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

if __package__:
    from . import capture_live_demo as capture
else:
    import capture_live_demo as capture

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"Real", "Satire/Parody", "False Connection", "Imposter", "Manipulated", "Misleading"}


def canonical(label):
    return capture.ALIASES.get(label, label)


def load_candidates(path):
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text())
    samples = data.get("candidates", [])
    if data.get("mode") != "live_candidates" or not 8 <= len(samples) <= 32:
        raise ValueError("Cần bộ 8–32 mẫu ứng viên đầu vào, mode live_candidates")
    cases, identities = [], set()
    image_root = (path.parent / "images").resolve()
    for sample in samples:
        identity, task, title = sample["id"], sample["task"], sample["title"]
        reference = canonical(sample["label"])
        allowed = {"Real", "Fake"} if task == "2way" else LABELS
        if task not in {"2way", "6way"} or reference not in allowed:
            raise ValueError("Task/nhãn ứng viên không hợp lệ")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", identity) or (task, identity) in identities:
            raise ValueError("ID ứng viên không hợp lệ hoặc bị trùng")
        identities.add((task, identity))
        image = (path.parent / sample["image"]).resolve()
        if not image.is_relative_to(image_root) or image.suffix.lower() not in {
            ".jpg",
            ".jpeg",
            ".png",
            ".webp",
        }:
            raise ValueError("Ảnh ứng viên phải nằm trong thư mục images của bộ mẫu")
        if not 0 < image.stat().st_size <= 8 * 1024 * 1024:
            raise ValueError("Ảnh vượt giới hạn upload 8 MB")
        if hashlib.sha256(image.read_bytes()).hexdigest() != sample["image_sha256"]:
            raise ValueError("Ảnh ứng viên đã đổi hash")
        phrases = sample["phrases"]
        if (
            not isinstance(title, str)
            or not title.strip()
            or not 1 <= len(phrases) <= 8
            or any(not p.strip() for p in phrases)
        ):
            raise ValueError("Cần tiêu đề gốc và 1–8 cụm đã rà soát")
        cases.append(
            dict(
                task=task,
                id=identity,
                title=title,
                reference=reference,
                spans=capture.reviewed_spans(title, phrases),
                input_image=str(image),
                image_sha256=sample["image_sha256"],
            )
        )
    for task, labels in [("2way", {"Real", "Fake"}), ("6way", LABELS)]:
        if {c["reference"] for c in cases if c["task"] == task} != labels:
            raise ValueError("Bộ ứng viên chưa phủ đủ nhãn của hai task")
    return cases


def covered_targets(results):
    return {
        (case["task"], row["method"], canonical(row["reference"]))
        for case in results
        for row in case.get("outcomes", [])
        if row.get("matches_reference")
        and row.get("screenshot_saved")
        and canonical(row["predicted"]) == canonical(row["reference"])
    }


def pending_methods(case, caps, results):
    supported = ["clip_image_title"]
    if case["task"] == "6way" and "fewshot_flat" in caps.get("methods", []):
        supported.append("fewshot_flat")
    covered = covered_targets(results)
    return [m for m in supported if (case["task"], m, canonical(case["reference"])) not in covered]


def remaining_targets(cases, caps, results):
    return sorted(
        {
            (case["task"], method, canonical(case["reference"]))
            for case in cases
            for method in pending_methods(case, caps, results)
        }
    )


def collect(page, base, cases, caps, output, manifest, timeout, pause_seconds):
    results = manifest["cases"]
    for index, case in enumerate(cases, 1):
        methods = pending_methods(case, caps, results)
        attempted = {
            row["method"]
            for previous in results
            if previous["task"] == case["task"] and previous["id"] == case["id"]
            for row in previous.get("outcomes", [])
        }
        methods = [method for method in methods if method not in attempted]
        if not methods:
            continue
        if results and pause_seconds:
            print(f"Nghỉ {pause_seconds} giây trước mẫu tiếp theo…", flush=True)
            page.wait_for_timeout(pause_seconds * 1000)
        print(f"[{index}/{len(cases)}] {case['task']} · cần {case['reference']} · {case['id']}", flush=True)
        try:
            result = capture.capture_case(
                page, base, case, output, timeout, only_correct=True, methods=methods
            )
        except Exception as error:
            result = dict(**case, status="failed", error=str(error))
        results.append(result)
        manifest["missing_correct_cases"] = remaining_targets(cases, caps, results)
        capture.dump(output / "manifest.json", manifest)
        if result["status"] == "failed":
            raise RuntimeError("Dừng ở lỗi vừa ghi trong manifest.json; không tự gửi lại job")
        if not manifest["missing_correct_cases"]:
            break
    return remaining_targets(cases, caps, results)


def run(args):
    from playwright.sync_api import sync_playwright

    cases = load_candidates(args.candidates)
    base = capture.origin(args.base_url)
    output = (
        args.resume.expanduser().resolve()
        if args.resume
        else ROOT / "outputs" / datetime.now().strftime("demo_live_selected_%Y%m%d_%H%M%S")
    )
    if args.resume:
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("mode") != "live_candidate_selection":
            raise ValueError("Cần thư mục demo_live_selected đã chạy trước")
        print(f"Tiếp tục {output}; giữ nguyên ảnh, chỉ chạy mẫu chưa thử cho nhãn còn thiếu.", flush=True)
    else:
        output.mkdir(exist_ok=False)
        manifest = dict(
            created_at=datetime.now(UTC).isoformat(),
            mode="live_candidate_selection",
            candidate_source=str(args.candidates),
            pipelines_kind="illustration_not_inference",
            cases=[],
        )
    capture.dump(output / "manifest.json", manifest)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not args.headed)
            try:
                page = browser.new_page(
                    viewport={"width": 1600, "height": 1100}, device_scale_factor=2, reduced_motion="reduce"
                )
                caps = capture.wait_worker(page, base, args.timeout)
                previous_caps = manifest.get("worker_capabilities")
                if previous_caps and (
                    previous_caps.get("bank_sha256") != caps.get("bank_sha256")
                    or previous_caps.get("methods") != caps.get("methods")
                ):
                    raise ValueError("Cấu hình worker đã đổi; không trộn kết quả hai cấu hình")
                manifest["worker_capabilities"] = caps
                if not manifest.get("pipelines"):
                    manifest["pipelines"] = capture.capture_pipelines(page, base, output, False)
                missing = collect(page, base, cases, caps, output, manifest, args.timeout, args.pause_seconds)
            finally:
                browser.close()
    except Exception as error:
        manifest["error"] = str(error)
        capture.dump(output / "manifest.json", manifest)
        print(f"Dừng: {error}\nKết quả đã lưu: {output}", flush=True)
        return 1
    (output / "README.txt").write_text(
        "4 ảnh mô hình là minh họa. Ảnh demo lấy từ job native mới, đúng nhãn tham chiếu.\n"
        "Chọn mẫu có chủ đích để trình diễn; không dùng bộ này tính accuracy toàn tập.\n"
        "Giữ toàn bộ job.json/CSV, kể cả dự đoán sai; không đổi model, nhãn hoặc điểm.\n"
        "Chỉ có phương pháp worker thực sự nạp; Contextual/StatA vẫn chưa có native endpoint.\n"
        "manifest.json ghi các nhãn/phương pháp còn thiếu; hết ứng viên thì dừng.\n",
        encoding="utf-8",
    )
    print(f"Đã lưu {len(list(output.rglob('*.png')))} ảnh: {output}", flush=True)
    if missing:
        for task, method, label in missing:
            print(f"Chưa có mẫu mới dự đoán đúng: {task} · {method} · {label}", flush=True)
        return 1
    print("Đủ một mẫu dự đoán đúng cho mỗi nhãn/phương pháp worker hỗ trợ.", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates", type=Path, default=ROOT / "docs/demo_live_candidates_20261203/candidates.json"
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--resume", type=Path, help="Giữ kết quả cũ, chỉ thử ứng viên mới cho nhãn còn thiếu")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--pause-seconds", type=int, default=5)
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    if not 30 <= args.timeout <= 3600 or not 0 <= args.pause_seconds <= 60:
        parser.error("timeout phải 30–3600, pause-seconds phải 0–60")
    raise SystemExit(run(args))
