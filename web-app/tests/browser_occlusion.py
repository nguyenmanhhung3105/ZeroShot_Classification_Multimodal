"""CPU browser render only: no Kaggle, model, network data or GPU compute."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/fakeddit_v3/web"
source = json.loads((ASSETS / "demo-cases.json").read_text())["samples"][0]
words = ["Paris", "café", "🙂"]
record = dict(
    labels=["Real", "Fake"],
    metadata=dict(
        title="Paris café 🙂",
        image_size=[100, 80],
        display_image="data:image/jpeg;base64," + source["image_base64"],
    ),
    evidence=dict(
        method="occlusion_deletion_v1",
        target=0,
        complete=True,
        evaluations=40,
        planned_evaluations=40,
        interventions=[],
    ),
)
for i in range(36):
    delta = 0.2 if i % 2 else -0.1
    record["evidence"]["interventions"].append(
        dict(
            kind="image",
            pair="i" + str(i),
            control=False,
            delta=delta,
            x1=i % 6 * 100 // 6,
            x2=(i % 6 + 1) * 100 // 6,
            y1=i // 6 * 80 // 6,
            y2=(i // 6 + 1) * 80 // 6,
            logits_before=[3, 2],
            logits_after=[3 - delta, 2 + delta],
        )
    )
for i, (a, b) in enumerate([(0, 5), (6, 10), (11, 12)]):
    record["evidence"]["interventions"].append(
        dict(
            kind="text",
            pair="t" + str(i),
            control=False,
            delta=0.1,
            start=a,
            end=b,
            text=words[i],
            logits_before=[3, 2],
            logits_after=[2.9, 2.1],
        )
    )
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--disable-gpu"])
    page = browser.new_page(viewport=dict(width=1440, height=1000))
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_content(
        '<html lang="vi"><meta charset="utf-8"><body><main style="margin:20px;max-width:1100px" id="test"></main></body></html>'
    )
    page.add_style_tag(path=str(ASSETS / "style.css"))
    page.add_script_tag(path=str(ASSETS / "evidence-ui.js"))
    page.evaluate('(r)=>document.querySelector("#test").append(EvidenceUI.render(r))', record)
    assert page.locator("svg rect").count() == 36
    assert page.locator(".evidence-word").count() == 3
    assert page.locator(".evidence-marked-title").inner_text() == "Paris café 🙂"
    assert "Integrated Gradients" not in page.locator("body").inner_text()
    page.locator("select").select_option("1")
    page.locator("svg rect").first.focus()
    page.keyboard.press("Enter")
    assert "điểm Fake giảm" in page.locator(".evidence-readout").inner_text()
    for width in [1440, 768, 390, 320]:
        page.set_viewport_size(dict(width=width, height=1000))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        page.screenshot(path=f"/tmp/occlusion-clean-{width}.png", full_page=True)
    assert not errors, errors
    browser.close()
print("PASS: browser signed scores, 36 regions, Unicode title, keyboard, four widths, no page errors")
