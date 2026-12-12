"""Run against preview.py with Playwright and the selected browser installed."""

import sys
from playwright.sync_api import sync_playwright
from .smoke import TEXT, ORIGINAL, screenshot

URL = "http://127.0.0.1:8788"
SIZES = [(320, 568), (390, 844), (412, 915), (768, 1024), (1024, 768), (1366, 768)]


def layouts(page):
    for width, height in SIZES:
        page.set_viewport_size({"width": width, "height": height})
        failures = page.evaluate("""() => {
          const nodes = document.querySelectorAll('body, main, section, fieldset, h1, h2, button, summary, dd, #status, #result, .preview-meta');
          return Array.from(nodes).filter(node =>
            node.scrollWidth > node.clientWidth + 1 && node.clientWidth > 0
          ).map(node => node.id || node.className || node.tagName);
        }""")
        assert not failures, (page.url, width, failures)
    page.set_viewport_size({"width": 360, "height": 740})


def run(browser):
    page = browser.new_page(has_touch=True, reduced_motion="reduce")
    page.set_default_timeout(12000)
    file = {"name": "screenshot" * 17 + ".png", "mimeType": "image/png", "buffer": screenshot()}
    page.goto(URL)
    layouts(page)
    page.keyboard.press("Tab")
    if page.evaluate("document.activeElement === document.body"):
        # WebKit can skip links with default keyboard navigation preferences.
        page.keyboard.press("Alt+Tab")
    if page.evaluate("document.activeElement === document.body"):
        page.locator(".wordmark").focus()
    assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle") != "none"
    page.locator('a[href="/draft.html"]').tap()
    page.wait_for_url("**/draft.html")
    layouts(page)
    with page.expect_file_chooser() as screenshot_picker:
        page.locator("#shot").tap()
    screenshot_picker.value.set_files(file)
    page.get_by_text("Review the extracted text", exact=False).wait_for(timeout=120000)
    assert "pump" in page.locator("#draft").input_value().lower()
    layouts(page)
    assert page.locator("#preview img").evaluate(
        "node => getComputedStyle(node).transitionDuration === '0s'"
    )
    page.locator("#draft").fill(TEXT)
    page.keyboard.press("Control+a")
    page.keyboard.press("Control+c")
    page.locator("#controls summary").tap()
    page.locator("#original").focus()
    page.keyboard.press("Control+v")
    assert page.locator("#original").input_value() == TEXT
    page.keyboard.press("Control+a")
    page.keyboard.type(ORIGINAL)
    page.locator("#check").press("Enter")
    page.locator("#result summary").first.wait_for(timeout=120000)
    page.locator("#result summary").first.tap()
    assert "shorter" in page.locator("#result").inner_text()
    layouts(page)
    print("PASS home, keyboard focus, OCR, paste, typing and draft edits", flush=True)
    page.goto(URL + "/upload.html")
    with page.expect_file_chooser() as picker:
        page.locator("#dropZone").press("Space")
    picker.value.set_files(file)
    page.locator("#previewImage img").wait_for()
    assert file["name"] in page.locator("#previewMeta").inner_text()
    layouts(page)
    page.locator("#startBtn").tap()
    page.locator("#viewResult").wait_for()
    page.locator("#viewResult").tap()
    page.wait_for_url("**/result.html")
    assert "880" in page.locator("#dimensions").inner_text()
    layouts(page)
    page.locator("#message").evaluate("(node) => node.textContent = 'longresult'.repeat(40)")
    layouts(page)
    print("PASS long filename, image validation and results at all six sizes", flush=True)


if __name__ == "__main__":
    with sync_playwright() as playwright:
        name = sys.argv[1]
        browser = (playwright.chromium.launch(channel="chrome") if name == "chrome"
                   else getattr(playwright, name).launch())
        run(browser)
        browser.close()
