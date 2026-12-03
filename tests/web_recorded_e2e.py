"""Browser QA for the five real recorded examples and visual simulations."""

import sys

from playwright.sync_api import sync_playwright


def main(base):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(base)
        page.wait_for_function("() => document.getElementById('local-state').textContent.includes('5 mẫu')")
        for index in range(5):
            page.locator('[data-page="setup"]').click()
            page.wait_for_selector("#view-setup:visible")
            page.locator(".demo-sample").nth(index).click()
            assert page.locator("#input-preview").is_visible()
            page.locator("#run").click()
            page.wait_for_selector("#view-results:visible")
            record = page.locator("#details").inner_text()
            import json

            result = json.loads(record)
            assert result["predicted_label"] == result["metadata"]["ground_truth"]
            assert result["execution_mode"] == "saved_result"
            assert "không chạy mô hình mới" in page.locator("#message").inner_text()
        page.locator('[data-page="setup"]').click()
        page.wait_for_selector("#view-setup:visible")
        page.locator("#title").fill("Changed title is not a saved example")
        page.locator("#run").click()
        page.wait_for_function("() => document.getElementById('form-feedback').dataset.error === 'true'")
        for width in [1440, 375]:
            page.set_viewport_size({"width": width, "height": 1000})
            page.locator('[data-page="simulations"]').click()
            page.wait_for_selector("#view-simulations:visible")
            for method in ["zero", "contextual", "few"]:
                page.locator(f"#sim-tab-{method}").click()
                for step in range(6):
                    page.locator("#sim-timeline button").nth(step).click()
                    assert f"Bước {step + 1} / 6" in page.locator("#sim-stage").inner_text()
                    assert page.locator("svg.model-stage").count() == 1
                    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                        width,
                        method,
                        step,
                    )
                page.screenshot(path=f"/tmp/vlm-simulation-{method}-{width}.png", full_page=True)
            page.locator('[data-page="setup"]').click()
            page.wait_for_selector("#view-setup:visible")
            assert page.locator(".demo-sample").count() == 5
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.screenshot(path=f"/tmp/vlm-demo-samples-{width}.png", full_page=True)
        assert not errors, errors
        browser.close()
        print(
            "PASS: five correct recorded samples, mismatch rejection, 36 SVG method/step/viewport states, no page errors or page overflow"
        )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765")
