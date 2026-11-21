"""Render the local HTML presentation and check navigation and layout."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Save page screenshots and a PDF; fail on missing images or overflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / ".runtime/slide-review")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected_slides = 14 if (ROOT / 'doc/results/siglip/final/audit/summary.json').exists() else 13
    if (ROOT/'doc/results/gsde/final/audit/summary.json').exists():
        expected_slides = 15
    if (ROOT/'doc/results/squashed_gsde/final/audit/summary.json').exists():
        expected_slides = 16
    if (ROOT/'doc/results/siglip_resolution/final/audit/summary.json').exists():
        expected_slides = 17
    if (ROOT/'doc/results/grasp_pose/final/audit/summary.json').exists():
        expected_slides = 18
    if (ROOT/'doc/results/curriculum/final/audit/summary.json').exists():
        expected_slides = 19
    if (ROOT/'doc/results/sparse_kl_drawer/final/audit/summary.json').exists():
        expected_slides = 20
    if (ROOT/'doc/results/bc_initialization/final/audit/summary.json').exists():
        expected_slides = 21
    if (ROOT/'doc/results/bc_learning_rate/final/audit/summary.json').exists():
        expected_slides = 22
    if (ROOT/'doc/results/aux_bc/final/audit/summary.json').exists():
        expected_slides = 23
    if (ROOT/'doc/results/aux_bc_budget/final/audit/summary.json').exists():
        expected_slides = 24
    if (ROOT/'doc/results/frozen_bc/final/verification.json').exists():
        from write_frozen_bc_slide import load_final_evidence
        assert load_final_evidence() is not None
        expected_slides = 25
    if (ROOT/'doc/results/frozen_reward/final/verification.json').exists():
        from write_frozen_reward_slide import load_final_evidence
        assert load_final_evidence() is not None
        expected_slides = 26
    if (ROOT/'doc/results/frozen_reward_budget/final/verification.json').exists():
        from write_frozen_reward_budget_slide import load_final_evidence
        assert load_final_evidence() is not None
        expected_slides = 27
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((ROOT / "doc/SLIDES.html").as_uri())
        page.evaluate("document.fonts.ready")
        assert page.locator("section").count() == expected_slides
        assert page.locator("img").evaluate_all("images => images.every(i => i.complete && i.naturalWidth > 0)")
        page.locator("#mode").click()
        assert page.locator("section:visible").count() == 1
        checks = []
        for index in range(expected_slides):
            if index:
                page.keyboard.press("ArrowRight")
            section = page.locator(f"#s{index + 1}")
            assert section.is_visible()
            box = section.bounding_box()
            overflow = section.evaluate("element => element.scrollWidth > element.clientWidth + 1")
            assert not overflow, f"Horizontal overflow on slide {index + 1}"
            assert box["height"] <= 850, f"Slide {index + 1} exceeds presentation viewport"
            section.screenshot(path=str(args.output / f"slide_{index + 1:02d}.png"))
            checks.append({"slide": index + 1, "height": box["height"], "horizontal_overflow": overflow})
        page.keyboard.press("ArrowLeft")
        assert page.locator(f"#s{expected_slides - 1}").is_visible()
        page.keyboard.press("Escape")
        assert page.locator("section:visible").count() == expected_slides
        page.emulate_media(media="print")
        page.pdf(path=str(args.output / "slides.pdf"), width="13.333in", height="7.5in",
                 print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        browser.close()
        assert not errors, errors
    (args.output / "layout_checks.json").write_text(json.dumps(checks, indent=2))
    print(f"Checked {expected_slides} slides, local images, navigation and horizontal layout; PDF at {args.output / 'slides.pdf'}")


if __name__ == "__main__":
    main()
