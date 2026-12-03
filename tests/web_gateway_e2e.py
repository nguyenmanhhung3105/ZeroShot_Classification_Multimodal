"""Test the copied v2 web and authenticated queue, using an explicitly marked QA worker."""

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright

from fakeddit_v3.demo_service import Store, make_handler


def main():
    store = Store()
    token = "qa-session-token-not-a-real-user-credential"
    web = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, token))
    web.RequestHandlerClass = make_handler(store, token, web_port=web.server_port)
    worker = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(store, token, worker_only=True, web_port=web.server_port)
    )
    for server in [web, worker]:
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, body, authorized=True):
        request = Request(
            f"http://127.0.0.1:{worker.server_port}" + path,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + (token if authorized else "invalid"),
            },
        )
        with urlopen(request, timeout=5) as result:
            return json.load(result)

    try:
        try:
            post("/worker/claim", {}, False)
            raise AssertionError("Missing auth accepted")
        except HTTPError as error:
            assert error.code == 401
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1050}, reduced_motion="reduce")
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{web.server_port}/#view-setup")
            page.wait_for_selector(".demo-sample")
            for task, count in [("2way", 2), ("6way", 6)]:
                page.locator(f'[data-demo-task="{task}"]').click()
                assert page.locator(".demo-sample").count() == count
                assert page.locator("#task").input_value() == task
                for index in range(count):
                    page.locator(".demo-sample").nth(index).click()
                    assert page.locator("#title").input_value()
                    page.locator("#select-none").click()
                    page.locator('#methods input[value="clip_image_title"]').check()
                    page.locator("#run").click()
                    page.wait_for_selector("#view-results:visible")
                    job = post("/worker/claim", {"worker": "explicit-qa-fixture"})["job"]
                    assert job["payload"]["task"] == task
                    assert len(job["payload"]["image"]) > 100
                    labels = (
                        ["Real", "Fake"]
                        if task == "2way"
                        else ["True", "Satire", "False Connection", "Imposter", "Manipulated", "Misleading"]
                    )
                    row = dict(
                        method="clip_image_title",
                        name="QA fixture — not model inference",
                        backbone="metaclip2",
                        pipeline="single",
                        modality="image_title",
                        status="complete",
                        predicted=labels[0],
                        score=1 / len(labels),
                        scores={k: 1 / len(labels) for k in labels},
                        seconds=0.1,
                        note="Synthetic API contract fixture only",
                    )
                    post(
                        "/worker/update",
                        {
                            "id": job["id"],
                            "lease": job["lease"],
                            "update": {"status": "complete", "rows": [row]},
                        },
                    )
                    page.wait_for_function(
                        "() => document.getElementById('completed-count').textContent.startsWith('1 /')"
                    )
                    page.locator(".detail-button").click()
                    page.wait_for_selector("#details[open]")
                    page.locator("#details-close").click()
                    page.locator('[data-page="setup"]').click()
                    page.wait_for_selector("#view-setup:visible")
            page.locator("#connection-open").click()
            page.wait_for_selector("#connection[open]")
            page.locator("#show-token").click()
            page.wait_for_selector("#token-box:visible")
            page.locator("#connection-close").click()
            assert page.locator("#connection-token").input_value() == ""
            for width in [1440, 375, 812]:
                page.set_viewport_size({"width": width, "height": 1000})
                page.locator('[data-page="simulations"]').click()
                page.wait_for_selector("#view-simulations:visible")
                for method, family in [
                    ("zero", "zero"),
                    ("contextual", "adaptation"),
                    ("few", "fewshot"),
                ]:
                    page.locator(f'#sim-families [data-family="{family}"]').click()
                    page.locator(f"#sim-tab-{method}").click()
                    count = page.locator("#sim-timeline button").count()
                    for index in range(count):
                        page.locator("#sim-timeline button").nth(index).click()
                        assert page.locator("#sim-visual svg").count() == 1
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
                            width,
                            method,
                            index,
                        )
                    page.screenshot(path=f"/tmp/legacy-v3-simulation-{method}-{width}.png", full_page=True)
                page.locator('[data-page="experiments"]').click()
                page.wait_for_selector("#view-experiments:visible")
                page.wait_for_selector("#exp-chart svg")
                for title in [
                    "Ma trận và cặp lớp nhầm lẫn",
                    "Chỉ số theo lớp",
                    "Phân bố lớp đánh giá",
                    "Biến thiên giữa các seed",
                ]:
                    page.locator("#exp-tabs").get_by_role("button", name=title, exact=True).click()
                    assert page.locator("#exp-chart svg").count() == 1
            assert not errors, errors
            browser.close()
        print(
            "PASS: 2+6 examples, both task payloads, authenticated claim/update, results/details, connection token clearing, original SVG simulations and v3 analytics at 3 widths. QA worker only, no real GPU inference."
        )
    finally:
        for server in [web, worker]:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
