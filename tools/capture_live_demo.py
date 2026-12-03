"""Capture report figures from the user's running web and connected native worker.

No server, tunnel or worker is started. No credentials are requested or captured.
Running this command submits the eight prepared demo cases to the existing worker.
Default output: four architecture figures and one results figure per sample/method.
"""

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit

# Whole phrases reviewed against the public demo titles, never chosen from a label/prediction.
PHRASES = {
    "58wpoj": ["inmates", "escape", "haitian prison"],
    "cq1fpso": ["that should", "balance", "the scales"],
    "cx86rq": ["the hail marys", "nostalgia", "is a drug"],
    "9c0myn": ["a bird", "in the sky"],
    "82le63": [
        "their plumage",
        "staring and striking",
        "the eastern atlantic",
        "started to die",
        "as a pet",
        "the southern cone of south america",
        "north america",
        "three genetically distinct groups",
    ],
    "7q3kgi": ["advertising poster", "italian war loans"],
}
ALIASES = {
    "True": "Real",
    "Imposter Content": "Imposter",
    "Manipulated Content": "Manipulated",
    "Misleading Content": "Misleading",
}


def origin(value):
    parts = urlsplit(value)
    if (
        parts.scheme != "http"
        or parts.hostname not in {"127.0.0.1", "localhost"}
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or parts.path not in {"", "/"}
        or not parts.port
    ):
        raise ValueError("Dùng HTTP origin của web local, ví dụ http://127.0.0.1:8765")
    return value.rstrip("/")


def reviewed_spans(title, phrases):
    spans = []
    for phrase in phrases:
        if title.count(phrase) != 1:
            raise ValueError(f"Tiêu đề mẫu đã đổi; cần rà lại cụm {phrase!r} trước khi chạy")
        start = title.index(phrase)
        spans.append([start, start + len(phrase)])
    spans.sort()
    if len(spans) > 8 or any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
        raise ValueError("Các cụm phải không chồng nhau và tối đa 8 cụm")
    return spans


def utf16_offset(text, position):
    return len(text[:position].encode("utf-16-le")) // 2


def cases_from(data):
    cases = []
    for task, key, expected in [("2way", "binary_samples", 2), ("6way", "samples", 6)]:
        samples = data.get(key, [])
        if len(samples) != expected:
            raise ValueError(f"Cần đủ {expected} mẫu {task}; web hiện có {len(samples)}")
        for sample in samples:
            identity, title = sample["id"], sample["title"]
            if identity not in PHRASES or not re.fullmatch(r"[a-zA-Z0-9_-]+", identity):
                raise ValueError(f"Mẫu {identity!r} chưa có cụm được rà soát cho script chụp")
            cases.append(
                dict(
                    task=task,
                    id=identity,
                    title=title,
                    reference=sample["label"],
                    spans=reviewed_spans(title, PHRASES[identity]),
                )
            )
    return cases


def require_live_job(job):
    if job.get("status") != "complete" or not job.get("rows"):
        raise ValueError("Job chưa hoàn tất hoặc không có kết quả")
    for row in job["rows"]:
        record = row.get("record") or {}
        if row.get("status") != "complete" or record.get("execution_mode") != "live_inference":
            raise ValueError("Không lấy ảnh báo cáo từ kết quả lỗi, replay hoặc model kiểm thử")
        if record.get("metadata", {}).get("encoder", {}).get("execution_mode") != "live_inference":
            raise ValueError(
                "Record không xác nhận encoder native; không chụp thành bằng chứng suy luận thật"
            )
        if not record.get("predicted_name") or not record.get("evidence", {}).get("interventions"):
            raise ValueError("Thiếu nhãn hoặc phép đo ảnh/cụm chữ; kiểm tra notebook worker mới")
    return job["rows"]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def label_coverage(cases, results):
    summary = {}
    for case in results:
        for outcome in case.get("outcomes", []):
            key = f"{case['task']}/{outcome['method']}"
            entry = summary.setdefault(key, {"predicted_labels": []})
            prediction = ALIASES.get(outcome["predicted"], outcome["predicted"])
            if prediction not in entry["predicted_labels"]:
                entry["predicted_labels"].append(prediction)
            expected = [
                ALIASES.get(sample["reference"], sample["reference"])
                for sample in cases
                if sample["task"] == case["task"]
            ]
            entry["missing_predicted_labels"] = [
                name for name in expected if name not in entry["predicted_labels"]
            ]
    return summary


def get_json(page, base, path):
    response = page.request.get(base + path, timeout=10000)
    if not response.ok:
        raise RuntimeError(f"Web trả HTTP {response.status} cho {path}")
    return response.json()


def wait_worker(page, base, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        health = get_json(page, base, "/api/health")
        if health.get("online") and health.get("state") == "ready":
            caps = health.get("capabilities", {})
            if caps.get("explanations") is not True or "clip_image_title" not in caps.get("methods", []):
                raise RuntimeError("Worker cần là notebook native mới, có hỗ trợ phân tích vùng ảnh/cụm chữ")
            return caps
        page.wait_for_timeout(1000)
    raise RuntimeError("Chưa thấy GPU sẵn sàng. Kết nối worker trước rồi chạy lại script")


def wait_job(page, base, job, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = get_json(page, base, "/api/jobs/" + quote(job["id"], safe=""))
        if job.get("status") in {"complete", "failed", "cancelled"}:
            break
        page.wait_for_timeout(2000)
    return job


def capture(page, selector, path):
    target = page.locator(selector or "body")
    target.wait_for(state="visible")
    # Font readiness and reduced motion avoid capturing half-rendered frames.
    page.evaluate("() => document.fonts.ready")
    target.evaluate(
        """async node => {
          await Promise.all(Array.from(node.querySelectorAll('img, image'))
            .filter(img => img.getClientRects().length > 0)
            .map(img => {
              if (img instanceof HTMLImageElement) return img.src ? img.decode() : Promise.resolve();
              const probe = new Image(); probe.src = img.href.baseVal; return probe.decode();
            }));
        }"""
    )
    if selector is None:
        page.evaluate("() => window.scrollTo({top: 0, left: 0, behavior: 'instant'})")
        page.screenshot(path=str(path), full_page=True, animations="disabled", timeout=30000)
    else:
        target.screenshot(path=str(path), animations="disabled", timeout=30000)


def capture_pipelines(page, base, output, all_steps):
    page.goto(base + "/#view-simulations")
    page.wait_for_selector("#sim-visual svg")
    folder = output / "00_pipelines"
    folder.mkdir()
    files = []
    for key, family in [
        ("system", "system"),
        ("zero", "zero"),
        ("contextual", "adaptation"),
        ("few", "fewshot"),
    ]:
        page.locator(f'#sim-families [data-family="{family}"]').click()
        page.locator(f"#sim-tab-{key}").click()
        steps = page.locator("#sim-timeline button")
        indices = range(steps.count()) if all_steps else [steps.count() - 1]
        for step in indices:
            steps.nth(step).click()
            target = folder / f"{key}_step_{step + 1:02d}.png"
            capture(page, "#sim-visual", target)
            files.append(str(target.relative_to(output)))
    return files


def capture_case(page, base, case, output, timeout, *, details=False, only_correct=False, methods=None):
    # A completed job may precede the next idle heartbeat by up to ten seconds.
    # Never submit another sample while the worker still reports busy/loading.
    caps = wait_worker(page, base, timeout)
    folder = output / f"{case['task']}_{case['id']}"
    folder.mkdir()
    page.goto(base + "/#view-setup")
    page.wait_for_selector('#classify-form[data-ready="true"]')
    page.locator("#task").select_option(case["task"])
    if case.get("input_image"):
        page.locator("#image").set_input_files(case["input_image"])
        page.locator("#title").fill(case["title"])
    else:
        sample = page.locator(f'#demo-picker [data-sample-id="{case["id"]}"]')
        sample.wait_for(state="visible")
        sample.click()
    if page.locator("#title").input_value() != case["title"]:
        raise RuntimeError("Tiêu đề trên web không khớp mẫu đã rà soát")
    supported = ["clip_image_title"]
    if case["task"] == "6way" and "fewshot_flat" in caps.get("methods", []):
        supported.append("fewshot_flat")
    methods = supported if methods is None else methods
    if not methods or not set(methods) <= set(supported):
        raise ValueError("Worker chưa hỗ trợ phương pháp/task được yêu cầu")
    for checkbox in page.locator("#methods input").all():
        checkbox.set_checked(checkbox.get_attribute("value") in methods)
    page.locator("#explain").check()
    page.locator("#explanation-language").select_option("en")
    page.locator("#evidence-clear-spans").click()
    for start, end in case["spans"]:
        page.locator("#title").evaluate(
            "(area,range) => {area.focus();area.setSelectionRange(range[0],range[1]);}",
            [utf16_offset(case["title"], start), utf16_offset(case["title"], end)],
        )
        page.locator("#evidence-add-span").click()
    if details:
        capture(page, ".configuration-grid", folder / "01_input.png")
    with page.expect_response(
        lambda r: r.url.endswith("/api/jobs") and r.request.method == "POST", timeout=12000
    ) as event:
        page.locator("#run").click()
    response = event.value
    if not response.ok:
        raise RuntimeError(f"Gửi yêu cầu thất bại: {response.status}")
    job = response.json()
    page.wait_for_selector("#view-results:not([hidden])")
    print(f"  Đã gửi {job['id']}; chờ Kaggle tối đa {timeout} giây…", flush=True)
    job = wait_job(page, base, job, timeout)
    # Keep the original API record, including partial/unvalidated evidence.
    dump(folder / "job.json", job)
    if job.get("status") not in {"complete", "failed", "cancelled"}:
        raise RuntimeError(
            f"Hết {timeout} giây chờ job {job['id']}; dừng, không gửi mẫu tiếp theo. "
            "Job có thể vẫn chạy trên Kaggle; xem trạng thái trên web."
        )
    rows = require_live_job(job)
    if case.get("input_image"):
        for row in rows:
            meta = row["record"].get("metadata", {})
            if meta.get("image_sha256") != case["image_sha256"] or meta.get("title") != case["title"]:
                raise ValueError("Kết quả không khớp ảnh/tiêu đề ứng viên đã gửi")
    page.wait_for_function(
        "id => {const s=document.querySelector('#job-status');return s.dataset.jobId===id&&s.textContent==='Hoàn tất';}",
        arg=job["id"],
        timeout=15000,
    )
    if details:
        capture(page, "#view-results .results-panel", folder / "02_predictions.png")
    outcomes = []
    for row in rows:
        method = row["method"]
        if method not in methods:
            raise RuntimeError("Worker trả phương pháp ngoài yêu cầu")
        record = row["record"]
        reference = ALIASES.get(case["reference"], case["reference"])
        matches = ALIASES.get(record["predicted_name"], record["predicted_name"]) == reference
        save_image = matches or not only_correct
        page.locator("#evidence-method").select_option(method)
        page.wait_for_selector("#evidence-content .evidence-view")
        if details and save_image:
            capture(page, "#evidence-panel", folder / f"03_{method}_influence.png")
        elif save_image:
            # The result view already contains the prediction table, input title,
            # original image with measured regions and measured phrases together.
            capture(page, None, folder / f"01_{method}_demo.png")
        observed = [r for r in record["evidence"]["interventions"] if not r.get("control")]
        regions = [r for r in observed if r["kind"] == "image"]
        words = [r for r in observed if r["kind"] == "text"]
        if details and save_image and regions:
            index = max(range(len(regions)), key=lambda i: abs(regions[i]["delta"]))
            page.locator('#evidence-content .evidence-image g[role="button"]').nth(index).click()
            capture(page, "#evidence-panel", folder / f"04_{method}_region_detail.png")
        if details and save_image and words:
            strongest = max(words, key=lambda r: abs(r["delta"]))
            marked = sorted(words, key=lambda r: r["start"])
            page.locator("#evidence-content .evidence-word").nth(marked.index(strongest)).click()
            capture(page, "#evidence-panel", folder / f"05_{method}_text_detail.png")
        with page.expect_download() as download:
            page.locator("#evidence-content button").filter(has_text="Tải bảng phép đo CSV").click()
        download.value.save_as(folder / f"{method}_measurements.csv")
        print(f"  {method}: dự đoán {record['predicted_name']} · nhãn tham chiếu {reference}", flush=True)
        outcomes.append(
            dict(
                method=method,
                predicted=record["predicted_name"],
                reference=reference,
                matches_reference=matches,
                screenshot_saved=save_image,
                evidence_status=record["evidence_status"],
                measured_regions=len(regions),
                measured_phrases=len(words),
            )
        )
    return dict(
        **case,
        job_id=job["id"],
        status="captured",
        outcomes=outcomes,
        files=[str(path.relative_to(output)) for path in sorted(folder.iterdir())],
    )


def run(args):
    from playwright.sync_api import sync_playwright

    base = origin(args.base_url)
    output = args.output or Path(__file__).resolve().parents[1] / "outputs" / datetime.now().strftime(
        "demo_capture_%Y%m%d_%H%M%S"
    )
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        created_at=datetime.now(UTC).isoformat(),
        pipelines_kind="illustration_not_inference",
        capture_mode="details" if args.details else "report",
        cases=[],
    )
    dump(output / "manifest.json", manifest)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=not args.headed)
            try:
                page = browser.new_page(
                    viewport={"width": 1600, "height": 1100}, device_scale_factor=2, reduced_motion="reduce"
                )
                wait_worker(page, base, args.timeout)
                cases = cases_from(get_json(page, base, "/demo-cases.json"))
                manifest["pipelines"] = capture_pipelines(page, base, output, args.all_steps)
                dump(output / "manifest.json", manifest)
                for index, case in enumerate(cases, 1):
                    if index > 1 and args.pause_seconds:
                        print(f"Nghỉ {args.pause_seconds} giây trước mẫu tiếp theo…", flush=True)
                        page.wait_for_timeout(args.pause_seconds * 1000)
                    print(f"[{index}/{len(cases)}] {case['task']} · {case['id']}", flush=True)
                    try:
                        result = capture_case(page, base, case, output, args.timeout, details=args.details)
                    except Exception as error:
                        result = dict(**case, status="failed", error=str(error))
                    manifest["cases"].append(result)
                    manifest["label_coverage"] = label_coverage(cases, manifest["cases"])
                    dump(output / "manifest.json", manifest)
                    if result["status"] == "failed":
                        print(
                            "Dừng: xem manifest.json; giữ nguyên dữ liệu đã thu, không gửi lại job tự động.",
                            flush=True,
                        )
                        break
            finally:
                browser.close()
    except Exception as error:
        manifest["error"] = str(error)
        dump(output / "manifest.json", manifest)
        print(f"Chưa hoàn tất; xem {output / 'manifest.json'}", flush=True)
        raise
    (output / "README.txt").write_text(
        "Ảnh pipeline là minh họa kiến trúc. Các thư mục task chứa job suy luận native mới.\n"
        "Mặc định: 4 ảnh mô hình và 1 ảnh kết quả cho mỗi mẫu/phương pháp thực thi.\n"
        "Các mẫu phủ nhãn tham chiếu, không đảm bảo model dự đoán đủ/đúng mọi nhãn.\n"
        "Giữ trạng thái bằng chứng trong hình; insufficient không có nghĩa là chưa đo.\n"
        "job.json giữ toàn bộ record/đối chứng; CSV giữ phép đo. manifest.json ghi cả dự đoán khác nhãn tham chiếu.\n"
        "Không dùng bộ mẫu demo này để thay số liệu accuracy/Macro-F1 của tập đánh giá.\n",
        encoding="utf-8",
    )
    print(f"Đã lưu {len(list(output.rglob('*.png')))} ảnh: {output}", flush=True)
    for key, coverage in manifest.get("label_coverage", {}).items():
        if coverage["missing_predicted_labels"]:
            print(
                f"{key}: chưa dự đoán ra các nhãn {', '.join(coverage['missing_predicted_labels'])}.",
                flush=True,
            )
    return (
        0 if len(manifest["cases"]) == 8 and all(c["status"] == "captured" for c in manifest["cases"]) else 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=int, default=600, help="Số giây chờ worker/mỗi job (mặc định 600)")
    parser.add_argument("--pause-seconds", type=int, default=10, help="Nghỉ giữa hai mẫu (mặc định 10 giây)")
    parser.add_argument(
        "--details",
        action="store_true",
        help="Chụp riêng đầu vào, bảng kết quả và các góc phân tích; mặc định gộp một ảnh/mẫu/phương pháp",
    )
    parser.add_argument(
        "--all-steps", action="store_true", help="Capture every step of all four pipeline views"
    )
    parser.add_argument("--headed", action="store_true", help="Watch the browser perform the demo")
    args = parser.parse_args()
    if not 30 <= args.timeout <= 3600:
        parser.error("--timeout phải trong khoảng 30–3600 giây")
    if not 0 <= args.pause_seconds <= 60:
        parser.error("--pause-seconds phải trong khoảng 0–60 giây")
    raise SystemExit(run(args))
