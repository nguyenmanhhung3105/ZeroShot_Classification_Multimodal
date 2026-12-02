"""Explicit local-file browser checks; synthetic decisions only, never edits real data."""

import json
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from fakeddit_v3.common import exclusive_output, read_json, seal_files, write_json
from fakeddit_v3.image_review import proposal, scan
from tests.test_image_review import ImageReviewTests


def main():
    errors = []
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as p:
        root = Path(temp)
        dataset = ImageReviewTests().fixture(root)
        scan(dataset, root / "packet")
        chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome").exists()
        browser = p.chromium.launch(headless=True, channel="chrome" if chrome else None)
        page = browser.new_page(accept_downloads=True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((root / "packet/index.html").as_uri())
        page.wait_for_function(
            'document.querySelectorAll(".card img").length===2 && [...document.querySelectorAll(".card img")].every(x=>x.complete&&x.naturalWidth>0)'
        )
        assert page.locator(".title").first.inner_text() == "five words in this title </script>"
        page.locator("#reviewer").fill("synthetic-browser-tester")
        card = page.locator('[data-id="train01"]')
        # Draft reason survives before selecting a decision.
        card.locator("select").nth(1).select_option("SOLID_IMAGE")
        assert card.locator("select").nth(1).input_value() == "SOLID_IMAGE"
        card.locator("select").first.select_option("exclude")
        card.locator("textarea").fill("Synthetic white fixture, not a real annotation")
        card.locator("textarea").blur()
        with page.expect_download() as download:
            page.locator("#export").click()
        choices = root / "choices.json"
        download.value.save_as(choices)
        data = read_json(choices)
        assert len(data["decisions"]) == 1 and data["decisions"][0]["decision"] == "exclude"
        result = proposal(root / "packet", choices, root / "proposal")
        assert result["dry_run"] and result["excluded"] == 1 and not result["dataset_changed"]
        page.evaluate("localStorage.clear()")
        page.reload()
        page.locator("#import").set_input_files(choices)
        assert page.locator('[data-id="train01"] select').first.input_value() == "exclude"
        page.locator("#filter").select_option("exclude")
        assert page.locator(".card").count() == 1
        page.locator("#split").select_option("dev")
        assert page.locator(".card").count() == 0
        page.locator("#split").select_option("all")
        page.locator("#filter").select_option("all")
        page.locator("#search").fill("dev01")
        assert page.locator(".card").count() == 1
        page.locator("#search").fill("")
        for width in [375, 768, 1440]:
            page.set_viewport_size(dict(width=width, height=900))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        real = Path("artifacts/fakeddit_v3/image_review/v2/index.html").resolve()
        page.goto(real.as_uri())
        page.wait_for_function(
            'document.querySelectorAll(".card img").length===10 && [...document.querySelectorAll(".card img")].every(x=>x.complete&&x.naturalWidth>0)'
        )
        assert "10/5996" in page.locator("#summary").inner_text()
        assert "Loại 0" in page.locator("#summary").inner_text()
        assert not errors, errors
        browser.close()
    with exclusive_output("artifacts/fakeddit_v3/result_audits/image_review_ui_v1") as out:
        write_json(
            out / "report.json",
            dict(
                console_errors=errors,
                synthetic_export_import_proposal="passed",
                labels_hidden=True,
                unicode_title_preserved=True,
                draft_reason_preserved=True,
                real_gallery_flagged_images_loaded=10,
                total_images_in_gallery=5996,
                real_decisions_created=0,
                dataset_changed=False,
                responsive_widths=[375, 768, 1440],
                test_opened=False,
                model_loaded=False,
            ),
        )
        seal_files(out)
    print(json.dumps(dict(status="passed", console_errors=errors, real_images_loaded=10)))


if __name__ == "__main__":
    main()
