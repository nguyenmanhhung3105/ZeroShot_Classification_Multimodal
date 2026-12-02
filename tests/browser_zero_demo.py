"""Explicit local browser verification with a synthetic zero-shot service, no weights/jobs."""

import json
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

from fakeddit_v3.common import exclusive_output, seal_files, write_json
from fakeddit_v3.demo import InferenceService, make_server
from fakeddit_v3.encoding import SyntheticEncoder, unit
from fakeddit_v3.zero_demo import FrozenPromptHead


def main():
    service = InferenceService()
    service.zero = True
    service.mode = "synthetic_demo"
    service.encoder = SyntheticEncoder()
    service.metadata = dict(regime="zero_shot", method_version="FAKE-BROWSER-TEST")
    rng = np.random.default_rng(3)
    service.head = FrozenPromptHead(
        {k: unit(rng.normal(size=(18, 8))).reshape(6, 3, 8) for k in ["image", "title"]}
    )
    server = make_server(service, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    try:
        with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
            image = Path(folder) / "fake.png"
            Image.new("RGB", (32, 32), (20, 60, 100)).save(image)
            browser = p.chromium.launch(headless=True, channel="chrome")
            page = browser.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.wait_for_function("document.querySelector('#mode').textContent.includes('zero_shot')")
            page.locator("#image").set_input_files(image)
            page.locator("#title").fill("A title with enough original words")
            for task, count in [("2way", 2), ("6way", 6)]:
                page.locator("#task").select_option(task)
                with page.expect_response(lambda r: r.url.endswith("/infer")) as response:
                    page.locator("#run").click()
                result = response.value.json()
                assert result["task"] == task and len(result["raw_logits"]) == count
                page.wait_for_function("!document.querySelector('#content').hidden")
                assert "softmax thô" in page.locator("#score").inner_text()
                saved = Path(folder) / f"{task}.json"
                saved.write_text(json.dumps(result))
                with page.expect_response(lambda r: r.url.endswith("/replay")) as response:
                    page.locator("#saved").set_input_files(saved)
                assert response.value.json()["execution_mode"] == "saved_result"
            for w in [375, 768, 1440]:
                page.set_viewport_size(dict(width=w, height=900))
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    with exclusive_output("artifacts/fakeddit_v3/result_audits/zero_demo_browser_v1") as out:
        write_json(
            out / "report.json",
            dict(
                status="passed",
                tasks=["2way", "6way"],
                synthetic_service=True,
                live_model_loaded=False,
                console_errors=errors,
                replay_without_recompute=True,
                widths=[375, 768, 1440],
                test_opened=False,
            ),
        )
        seal_files(out)
    print("Browser passed: both tasks, replay, score labeling, responsive layouts")


if __name__ == "__main__":
    main()
