"""Full UI request/worker/overlay checks with a clearly labelled local test predictor."""

import argparse
import base64
import copy
import json
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect, sync_playwright

from fakeddit_v3.demo_inference import Engine
from fakeddit_v3.demo_service import Store, make_handler


def main():
    from test_demo_explanations import payload, service

    store = Store()
    store.heartbeat(
        {
            "worker": "UI-TEST-NO-GPU",
            "state": "ready",
            "message": "Kiểm thử giao diện bằng model giả",
            "capabilities": {"explanations": True},
            "backbones": ["metaclip2"],
        }
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, "local-ui-test-token"))
    server.RequestHandlerClass = make_handler(store, "local-ui-test-token", web_port=server.server_port)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    stop = threading.Event()

    def worker():
        few = service()
        few.zero = False
        predict_few = few.infer

        def delayed_few(request):
            time.sleep(2.5)  # First row renders before the second method finishes.
            return predict_few(request)

        few.infer = delayed_few
        engine = Engine(service(), few)
        while not stop.is_set():
            job = store.claim("UI-TEST-NO-GPU")
            if job:

                def emit(event, job=job):
                    event = copy.deepcopy(event)
                    for row in event.get("rows", []):
                        if row.get("record"):
                            row["record"]["execution_mode"] = "synthetic_demo"
                            row["note"] = "Kiểm thử giao diện, không phải kết quả GPU thật"
                    store.update(job["id"], job["lease"], event)

                try:
                    emit(engine.run(job["payload"], emit))
                except Exception as error:
                    emit({"status": "failed", "message": f"QA worker: {type(error).__name__}: {error}"})
            stop.wait(0.02)

    worker_thread = threading.Thread(target=worker, daemon=True)
    server_thread.start()
    worker_thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}/#view-setup")
            page.wait_for_selector('#classify-form[data-ready="true"]')

            def submit_and_finish(label):
                try:
                    with page.expect_response(
                        lambda response: (
                            response.url.endswith("/api/jobs") and response.request.method == "POST"
                        ),
                        timeout=8000,
                    ) as event:
                        page.locator("#run").click()
                except PlaywrightTimeoutError as error:
                    state = page.evaluate("""() => ({
                        ready:document.querySelector('#classify-form').dataset.ready,
                        formError:document.querySelector('#form-error').textContent,
                        appError:document.querySelector('#app-error').textContent,
                        file:document.querySelector('#image').files[0]?.name,
                        invalid:Array.from(document.querySelector('#classify-form').elements)
                            .filter(n=>n.willValidate&&!n.validity.valid).map(n=>({id:n.id,message:n.validationMessage})),
                        methods:Array.from(document.querySelectorAll('#methods :checked')).map(n=>n.value),
                        backbones:Array.from(document.querySelectorAll('#backbones :checked')).map(n=>n.value)
                    })""")
                    raise AssertionError(
                        f"{label}: no job submitted; UI={json.dumps(state, ensure_ascii=False)}; JS={errors}"
                    ) from error
                response = event.value
                body = response.json()
                assert response.ok, (label, response.status, body)
                expect(page.locator("#job-status")).to_have_attribute("data-job-id", body["id"])
                try:
                    expect(page.locator("#job-status")).to_have_text("Hoàn tất", timeout=30000)
                except AssertionError as error:
                    latest = page.request.get(
                        f"http://127.0.0.1:{server.server_port}/api/jobs/{body['id']}"
                    ).json()
                    raise AssertionError(
                        f"{label}: job not complete; API={latest.get('status')}/{latest.get('message')}; JS={errors}"
                    ) from error

            for task in ["2way", "6way"]:
                request = payload(task)
                page.locator("#task").select_option(task)
                if task == "6way":
                    page.locator('#methods input[value="fewshot_flat"]').check()
                page.locator("#image").set_input_files(
                    {
                        "name": "ui-test.png",
                        "mimeType": "image/png",
                        "buffer": base64.b64decode(request["image"]),
                    }
                )
                page.locator("#title").fill(request["title"])
                page.locator("#evidence-clear-spans").click()
                for word in ["Paris", "café", "rain"]:
                    page.locator("#evidence-words button").filter(has_text=word).click()
                expect(page.locator("#file-name")).to_have_text("ui-test.png")
                submit_and_finish(task)
                expect(page.locator("#evidence-panel")).to_be_visible()
                expect(page.locator("#evidence-method option")).to_have_count(2 if task == "6way" else 1)
                if task == "6way":
                    page.locator("#evidence-method").select_option("fewshot_flat")
                assert page.locator("#evidence-content .evidence-image g[role=button]").count() == 16
                assert page.locator("#evidence-content .evidence-word").count() == 3
                expect(page.locator("#evidence-content")).to_contain_text("không phải dự đoán GPU thật")
                expect(page.locator("#evidence-content")).to_contain_text("bằng chứng chưa được xác nhận")
                page.locator("#evidence-content .evidence-word").filter(has_text="Paris").click()
                expect(page.locator("#evidence-content .evidence-readout")).to_contain_text("Δ = +1.0000")
                image_box = page.locator("#evidence-content .evidence-image img").bounding_box()
                region_boxes = page.locator("#evidence-content .evidence-image g[role=button]").evaluate_all(
                    "nodes => nodes.map(n => {const b=n.getBoundingClientRect();return {x:b.x,y:b.y,width:b.width,height:b.height};})"
                )
                for box in region_boxes:
                    assert box["x"] >= image_box["x"] - 2 and box["y"] >= image_box["y"] - 2, (
                        "region escapes image",
                        box,
                        image_box,
                    )
                    assert box["x"] + box["width"] <= image_box["x"] + image_box["width"] + 2
                    assert box["y"] + box["height"] <= image_box["y"] + image_box["height"] + 2
                page.locator("#evidence-content .evidence-image g[role=button]").first.click()
                expect(page.locator("#evidence-content .evidence-readout")).to_contain_text("Vùng 1:")
                for width in [1440, 1024, 768, 375]:
                    page.set_viewport_size({"width": width, "height": 1000})
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                    box = page.locator("#evidence-content .evidence-image img").bounding_box()
                    overlay = page.locator("#evidence-content .evidence-image svg").bounding_box()
                    assert (
                        abs(box["width"] - overlay["width"]) <= 2
                        and abs(box["height"] - overlay["height"]) <= 2
                    )
                page.set_viewport_size({"width": 1440, "height": 1000})
                with page.expect_download() as event:
                    page.locator("#evidence-content button").filter(has_text="Tải bảng phép đo CSV").click()
                assert "control" in Path(event.value.path()).read_text(encoding="utf-8-sig")
                with page.expect_download() as event:
                    page.locator("#download").click()
                job = json.loads(Path(event.value.path()).read_text())
                record = job["rows"][0]["record"]
                assert record["metadata"]["title"] == request["title"]
                assert record["evidence_status"] == "insufficient"
                assert (
                    len(
                        [
                            r
                            for r in record["evidence"]["interventions"]
                            if r["kind"] == "text" and not r["control"]
                        ]
                    )
                    == 3
                )
                page.get_by_role("navigation").get_by_role(
                    "link", name="Cấu hình suy luận", exact=True
                ).click()
            page.locator("#explain").uncheck()
            submit_and_finish("analysis disabled")
            expect(page.locator("#evidence-content")).to_contain_text("Chưa có phép đo")
            assert not errors, errors
            browser.close()
        print(
            "PASS: 2-way/6-way job to measured regions/words, Unicode/EXIF-aligned overlay, QA/insufficient labels, CSV/JSON export, 4 viewports and disabled-analysis path; no GPU or image exports"
        )
    finally:
        stop.set()
        worker_thread.join(timeout=5)
        server.shutdown()
        server.server_close()
        server_thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-only", action="store_true", help="Skip the already checked pipeline diagrams"
    )
    args = parser.parse_args()
    if not args.evidence_only:
        from browser_architecture import main as pipelines

        pipelines()
    main()
