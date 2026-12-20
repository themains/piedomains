"""In-page text extraction must not cost a page whose HTML was already captured.

fish307.com and bunches.co.uk mutate their DOM while the extraction script runs
(``NotFoundError`` from ``remove()``), and fitnessfactory.com patches a built-in
the script relies on (``TypeError``). All three had loaded and had their HTML
captured, yet were reported as failed fetches.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from piedomains.fetch import PlaywrightFetcher

from .conftest import skip_if_no_browser

HTML = (
    "<html><body><h1>Garden supplies</h1><p>Lawn mowers, hedge trimmers and "
    "seeds delivered next day. "
    + "Compost, planters, watering cans, gloves and pruning shears in stock. " * 4
    + "</p></body></html>"
)


class _ThrowingPage:
    async def evaluate(self, script, *args):
        raise RuntimeError(
            "Page.evaluate: NotFoundError: Failed to execute 'remove' on 'Element'"
        )


def test_failed_evaluate_falls_back_to_captured_html():
    text = asyncio.run(
        PlaywrightFetcher()._rendered_text(_ThrowingPage(), "https://x.test/", HTML)
    )
    assert "lawn mowers" in text.lower()


@skip_if_no_browser()
def test_page_that_breaks_the_script_is_still_fetched():
    """A real page that removes a built-in the extraction script calls."""
    from playwright.async_api import async_playwright

    hostile = HTML.replace(
        "<body>", "<body><script>NodeList.prototype.forEach = undefined;</script>"
    )

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(body=hostile, content_type="text/html"),
                )
                fetcher = PlaywrightFetcher()
                # Politeness asks the real host for robots.txt; page.route only
                # intercepts the browser, so keep the test off the network.
                with patch.object(fetcher, "_be_polite", AsyncMock()):
                    return await fetcher._extract_from_page(page, "https://x.test/")
            finally:
                await browser.close()

    result = asyncio.run(go())
    assert result.success, result.error
    assert "lawn mowers" in result.text.lower()
    assert "Garden supplies" in result.html


def _fetch(html, shot, **patches):
    from playwright.async_api import async_playwright

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(body=html, content_type="text/html"),
                )
                fetcher = PlaywrightFetcher()
                with patch.object(fetcher, "_be_polite", AsyncMock()):
                    if "screenshot_error" in patches:
                        with patch.object(
                            fetcher,
                            "_capture_screenshot",
                            AsyncMock(side_effect=patches["screenshot_error"]),
                        ):
                            return await fetcher._extract_from_page(
                                page, "https://x.test/", str(shot)
                            )
                    return await fetcher._extract_from_page(
                        page, "https://x.test/", str(shot)
                    )
            finally:
                await browser.close()

    return asyncio.run(go())


STYLED = HTML.replace(
    "<html><body>",
    "<html><head><title>Garden shop</title>"
    "<style>html, body { background: rgb(0, 0, 200); }</style></head><body>",
)


@skip_if_no_browser()
def test_screenshot_is_of_the_styled_page(tmp_path):
    """The text read deletes <style>; the screenshot used to come after it."""
    from PIL import Image

    shot = tmp_path / "shot.png"
    result = _fetch(STYLED, shot)
    assert result.success, result.error
    with Image.open(shot) as image:
        assert image.convert("RGB").getpixel((5, 5)) == (0, 0, 200)


@skip_if_no_browser()
def test_failed_screenshot_keeps_the_fetch(tmp_path):
    """A screenshot timing out on a web font used to throw away text that loaded."""
    result = _fetch(
        STYLED, tmp_path / "shot.png", screenshot_error=TimeoutError("fonts")
    )
    assert result.success, result.error
    assert result.screenshot_path == ""
    assert "lawn mowers" in result.text.lower()
    assert "lawn mowers" in result.html.lower()
    assert result.title == "Garden shop"


@skip_if_no_browser()
def test_a_screenshot_leaves_the_page_as_it_was(tmp_path):
    """Hiding the caret for a screenshot left `style=""` on every input, textarea and
    editable element. The text is read after the screenshot, so a page whose CSS
    reacts to that attribute showed the text reader a different page."""
    from playwright.async_api import async_playwright

    page_html = (
        "<html><body><input autofocus><textarea></textarea><p>text</p></body></html>"
    )

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.set_content(page_html)
                before = await page.evaluate("document.documentElement.outerHTML")
                await PlaywrightFetcher()._capture_screenshot(
                    page, str(tmp_path / "s.png")
                )
                return before, await page.evaluate("document.documentElement.outerHTML")
            finally:
                await browser.close()

    before, after = asyncio.run(go())
    assert after == before


def test_fallback_text_is_body_only_so_the_floor_counts_the_title_once():
    """The live floor adds the head itself; the fallback must not add it too."""
    html = (
        "<html><head><title>Harbor ferry schedules and ticket prices</title></head>"
        "<body><p>" + " ".join(f"word{i}" for i in range(20)) + "</p></body></html>"
    )
    text = asyncio.run(
        PlaywrightFetcher()._rendered_text(_ThrowingPage(), "https://x.test/", html)
    )
    assert "harbor" not in text.lower()
    assert len(text.split()) == 20
