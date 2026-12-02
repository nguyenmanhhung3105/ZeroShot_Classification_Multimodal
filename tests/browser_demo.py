"""Run explicitly: python tests/browser_demo.py. Uses only the synthetic demo."""

import json
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from fakeddit_v3.common import exclusive_output, write_json
from fakeddit_v3.demo import InferenceService, make_server


def main():
    root = Path(__file__).resolve().parents[1]
    server = make_server(InferenceService(synthetic=True), 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    failed = []
    report = {"mode": "synthetic_demo", "baseline": "absent", "visual_regression": "INCONCLUSIVE"}
    try:
        with exclusive_output(root / "artifacts/fakeddit_v3/browser_qa") as stage, sync_playwright() as p:
            chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").exists()
            browser = p.chromium.launch(headless=True, channel="chrome" if chrome else None)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "response", lambda response: failed.append(response.url) if response.status >= 400 else None
            )
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#image").set_input_files(root / "docs/assets/cat.jpg")
            page.locator("#title").fill("Một chú mèo đang nhìn về phía máy ảnh")
            page.locator("#explain").check()
            page.locator("#run").click()
            page.locator("#content").wait_for(state="visible")
            assert "MINH HỌA TỔNG HỢP" in page.locator("#message").inner_text()
            assert "insufficient" in page.locator("#states").inner_text()
            with page.expect_download() as download:
                page.locator("#download").click()
            saved = stage / "saved.json"
            download.value.save_as(saved)
            page.reload()
            requests = []
            page.on("request", lambda request: requests.append(request.url))
            page.locator("#saved").set_input_files(saved)
            page.locator("#content").wait_for(state="visible")
            assert not any(url.endswith("/infer") for url in requests)
            assert json.loads(page.locator("#details").text_content())["execution_mode"] == "saved_result"
            for width in [375, 768, 1440]:
                page.set_viewport_size({"width": width, "height": 1000})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.screenshot(path=str(stage / f"{width}.png"), full_page=True)
            assert page.locator("input:not([type=hidden]),textarea,select").evaluate_all(
                "nodes => nodes.every(n => n.labels && n.labels.length > 0)"
            )
            assert not errors, errors
            assert not failed, failed
            report.update(
                console_errors=errors,
                failed_http=failed,
                form="PASS",
                download_replay_without_inference="PASS",
                responsive_widths=[375, 768, 1440],
                labels="PASS",
                wcag_full_audit="NOT_RUN",
                verdict="INCONCLUSIVE: no visual baseline or full accessibility audit",
            )
            write_json(stage / "report.json", report)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
