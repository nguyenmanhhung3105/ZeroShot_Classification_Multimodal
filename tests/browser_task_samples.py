"""Both task pickers and all eight replay flows; no model, dataset or GPU required."""

import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from fakeddit_v3.demo import InferenceService, make_server


def run(base):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base + "/#view-setup")
        page.wait_for_selector(".demo-sample")
        for task, count in [("2way", 2), ("6way", 6)]:
            page.locator(f'[data-demo-task="{task}"]').click()
            assert page.locator("#task").input_value() == task
            assert page.locator(".demo-sample").count() == count
            ids = page.locator(".demo-sample").evaluate_all("nodes => nodes.map(n => n.dataset.sampleId)")
            assert "csz019q" not in ids
            for identity in ids:
                page.locator(f'[data-sample-id="{identity}"]').click()
                assert page.locator("#preview").is_visible()
                assert page.locator("#title").input_value()
                assert page.locator("#task").input_value() == task
                with page.expect_response(lambda response: response.url.endswith("/api/jobs")) as event:
                    page.locator("#run").click()
                job = event.value.json()
                assert event.value.status == 200, job
                assert job["task"] == task
                assert job["record"]["execution_mode"] == "saved_result"
                assert len(job["record"]["raw_logits"]) == (2 if task == "2way" else 6)
                page.wait_for_selector("#view-results:visible")
                assert "không chạy mô hình mới" in page.locator("#job-message").inner_text()
                page.locator('[data-page="setup"]').click()
                page.wait_for_selector("#view-setup:visible")
        # The select and task buttons must stay synchronized in either direction.
        page.locator("#task").select_option("2way")
        assert page.locator(".demo-sample").count() == 2
        assert page.locator('[data-demo-task="2way"]').get_attribute("aria-pressed") == "true"
        for width in [1440, 768, 375]:
            page.set_viewport_size({"width": width, "height": 1000})
            for task in ["2way", "6way"]:
                page.locator(f'[data-demo-task="{task}"]').click()
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, task)
            page.screenshot(path=f"/private/tmp/demo-task-samples-{width}.png", full_page=True)
        assert not errors, errors
        browser.close()
        print("PASS: 2 binary + 6 six-way samples, native task results, synchronized controls, 3 widths, no JS errors")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        path = Path(__file__).resolve().parents[1] / "src/fakeddit_v3/web/demo-cases.json"
        service = InferenceService(demo_cases=path)
        server = make_server(service, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run(f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
