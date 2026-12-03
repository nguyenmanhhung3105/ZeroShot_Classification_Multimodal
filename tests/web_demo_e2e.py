"""Run explicitly: python tests/web_demo_e2e.py. Synthetic inputs only."""

import io
import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
from playwright.sync_api import sync_playwright

from fakeddit_v3.demo import InferenceService, make_server


def run(base):
    with sync_playwright() as browser_api:
        browser = browser_api.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))

        def visit(section):
            page.locator(f'[data-page="{section}"]').click()
            page.wait_for_selector(f"#view-{section}:visible")

        page.goto(base)
        page.wait_for_function(
            "() => document.getElementById('local-state').textContent.includes('Minh họa')"
        )
        for link in page.locator("[data-page]").all():
            link.click()
            page.wait_for_selector(f"#view-{link.get_attribute('data-page')}:visible")
            assert page.locator(".page-view:visible").count() == 1
        visit("simulations")
        page.locator("#sim-next").click()
        assert "Bước 2" in page.locator("#sim-stage").inner_text()
        page.locator("#sim-tab-few").click()
        assert "Support train" in page.locator("#sim-stage").inner_text()
        page.locator("#sim-play").click()
        page.wait_for_function("() => document.getElementById('sim-stage').textContent.includes('Bước 2')")
        page.locator("#sim-play").click()
        visit("setup")
        assert page.locator('#task option[value="2way"]').is_disabled()
        page.locator("#title").fill("A landscape under the blue sky")
        data = io.BytesIO()
        Image.new("RGB", (160, 100), "#78a8bc").save(data, format="PNG")
        payload = {"name": "sample.png", "mimeType": "image/png", "buffer": data.getvalue()}
        page.locator("#image").set_input_files(payload)
        assert page.locator("#input-preview").is_visible()
        page.locator("#view-setup details summary").click()
        page.locator("#spans").fill("invalid")
        page.locator("#run").click()
        page.wait_for_function("() => document.getElementById('form-feedback').dataset.error === 'true'")
        assert page.locator("#view-setup").is_visible()
        page.locator("#spans").fill("[]")
        page.locator("#run").click()
        page.wait_for_selector("#content:visible")
        assert page.locator(".class-score").count() == 6
        assert "MINH HỌA" in page.locator("#message").inner_text()
        assert page.locator("#preview").is_visible()
        with page.expect_download() as download_event:
            page.locator("#download").click()
        record_path = Path("/tmp/fakeddit-e2e-result.json")
        download_event.value.save_as(record_path)
        record = json.loads(record_path.read_text())
        assert record["execution_mode"] == "synthetic_demo"
        page.screenshot(path="/tmp/fakeddit-results-desktop.png", full_page=True)
        visit("history")
        assert page.locator(".history-item").count() == 1
        page.locator("#saved").set_input_files(str(record_path))
        page.wait_for_function(
            "() => document.getElementById('details').textContent.includes('saved_result')"
        )
        visit("experiments")
        assert page.locator("#metrics-rows tr").count() == 8
        page.locator("#metrics-file").set_input_files(
            {
                "name": "metrics.json",
                "mimeType": "application/json",
                "buffer": json.dumps(
                    {
                        "results": [
                            {
                                "method": "Test fixture",
                                "task": "6way",
                                "split": "dev",
                                "accuracy": 0.5,
                                "macro_f1": 0.4,
                            }
                        ]
                    }
                ).encode(),
            }
        )
        page.wait_for_selector("#metrics-rows tr")
        for width, height in [(1440, 1000), (375, 812), (812, 375)]:
            page.set_viewport_size({"width": width, "height": height})
            for section in ["overview", "simulations", "setup", "results", "experiments", "history"]:
                visit(section)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width, section)
            visit("setup")
            page.screenshot(path=f"/tmp/fakeddit-setup-{width}.png", full_page=True)
        assert not errors, errors
        browser.close()
        print(
            "PASS: navigation, simulation, upload, validation, prediction, scores, download/replay, history, metrics, three viewport sizes; no browser errors"
        )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        server = make_server(InferenceService(synthetic=True), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            for headers in [{"Origin": "http://evil.example"}, {"Host": "evil.example"}]:
                try:
                    urlopen(Request(base + "/status", headers=headers), timeout=5)
                    raise AssertionError("Foreign origin/host was accepted")
                except HTTPError as error:
                    assert error.code == 403
            run(base)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
