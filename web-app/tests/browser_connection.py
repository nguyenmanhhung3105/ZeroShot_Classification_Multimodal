"""Browser check with intercepted APIs only; never starts Kaggle or sends user data."""

import json
import mimetypes
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/fakeddit_v3/web"


def main():
    state = {"phase": "disconnected", "online": False, "state": "disconnected"}
    calls = []
    screenshots = Path("/tmp/fakeddit-connection-preview")
    screenshots.mkdir(exist_ok=True)

    def route_request(route):
        from urllib.parse import urlsplit

        path = urlsplit(route.request.url).path
        calls.append((route.request.method, path))
        if path == "/api/catalog":
            value = {
                "backbones": {"metaclip2": "MetaCLIP2"},
                "methods": [
                    {
                        "id": "clip_image_title",
                        "name": "Zero-shot",
                        "modality": "image_title",
                        "pipeline": "single",
                    },
                    {
                        "id": "fewshot_flat",
                        "name": "Few-shot",
                        "modality": "image_title",
                        "pipeline": "single",
                    },
                    {
                        "id": "contextual_zero",
                        "name": "Contextual zero-shot",
                        "modality": "image_title",
                        "pipeline": "single",
                    },
                ],
                "connection_mode": "automatic",
            }
        elif path == "/api/connection":
            if state.pop("fail_next", False):
                state.update(
                    phase="failed",
                    state="failed",
                    online=False,
                    message="Không khởi động được notebook; vui lòng thử lại",
                )
            elif not state["online"]:
                state.update(
                    phase="queued", state="queued", online=False, message="Đang chờ Kaggle khởi động notebook"
                )
            value = {**state, "session": "browser-fixture-session-" + "x" * 32}
        elif path == "/api/connection/disconnect":
            value = {"ok": True}
        elif path in ("/api/health", "/api/connection/heartbeat"):
            value = state
        elif path == "/api/jobs":
            value = []
        elif path.startswith("/api/"):
            route.fulfill(status=404, json={"error": "Fixture route not found"})
            return
        else:
            target = ASSETS / ("index.html" if path in ("/", "/classifier") else path.lstrip("/"))
            if not target.is_file():
                route.fulfill(status=404, body="Not found")
                return
            route.fulfill(
                status=200,
                body=target.read_bytes(),
                content_type=mimetypes.guess_type(target.name)[0] or "application/octet-stream",
            )
            return
        route.fulfill(status=200, json=value)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1365, "height": 900})
        context.route("http://fixture.test/**", route_request)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.clock.install()
        page.goto("http://fixture.test/classifier")
        page.wait_for_function("document.getElementById('classify-form').dataset.ready === 'true'")
        assert not page.locator("#connection").is_visible()
        assert not any(path == "/api/connection" for _, path in calls)
        page.locator("#connection-open").click()
        page.wait_for_selector("#connection-progress li:nth-child(2).is-current")
        assert page.locator("#connection-progress li:nth-child(1)").get_attribute("class") == "is-complete"
        for width in (1365, 768, 390):
            page.set_viewport_size({"width": width, "height": 900})
            page.screenshot(path=str(screenshots / f"popup-{width}.png"))
            assert page.locator("#connection").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
        page.set_viewport_size({"width": 1365, "height": 900})
        page.locator("#connection-close").click()
        assert not page.locator("#connection").is_visible()
        page.locator("#connection-open").click()
        assert sum(path == "/api/connection" for _, path in calls) == 1, (
            "Reopening progress must not re-launch"
        )
        state.update(phase="loading", state="loading", online=False, message="Đang tải mô hình")
        page.clock.run_for(5100)
        page.wait_for_selector("#connection-progress li:nth-child(3).is-current")
        assert page.locator("#connection").is_visible()
        state.update(
            phase="ready",
            state="ready",
            online=True,
            message="GPU sẵn sàng",
            capabilities={"methods": ["clip_image_title"], "explanations": True},
        )
        page.clock.run_for(5100)
        page.wait_for_function("!document.getElementById('connection').open")
        assert "sẵn sàng" in page.locator("#gpu-state").inner_text()
        assert sum(path == "/api/connection" for _, path in calls) == 1
        page.locator('[data-page="setup"]').first.click()
        page.locator("#task").select_option("6way")
        assert page.locator('input[value="fewshot_flat"]').is_disabled()
        state["capabilities"]["methods"] = ["clip_image_title", "contextual_zero", "fewshot_flat"]
        page.clock.run_for(21000)
        page.wait_for_function("!document.querySelector('input[value=fewshot_flat]').disabled")
        for task in ("2way", "6way"):
            page.locator("#task").select_option(task)
            for method in state["capabilities"]["methods"]:
                choice = page.locator(f'#methods input[value="{method}"]')
                assert choice.count() == 1 and choice.is_enabled(), (task, method)
                choice.check()
            assert page.locator("#methods input:checked").count() == 3
        with context.expect_event(
            "request", predicate=lambda request: request.url.endswith("/api/connection/disconnect")
        ):
            page.reload()
        page.wait_for_function("document.getElementById('classify-form').dataset.ready === 'true'")
        assert not page.locator("#connection").is_visible(), "Reload must not auto-start or open a popup"
        state.update(fail_next=True)
        page.locator("#connection-open").click()
        page.wait_for_selector("#connection-retry:visible")
        assert page.locator("#connection").is_visible(), "Failed launch must remain visible"
        page.screenshot(path=str(screenshots / "popup-error.png"))
        assert not errors, errors
        browser.close()
    print(
        json.dumps(
            {
                "result": "PASS",
                "journeys": [
                    "no automatic launch",
                    "queued/loading/ready",
                    "auto-close",
                    "three breakpoints",
                    "pagehide disconnect beacon",
                ],
                "screenshots": str(screenshots),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
