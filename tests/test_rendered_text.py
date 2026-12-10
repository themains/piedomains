"""In-page text extraction must not cost a page whose HTML was already captured.

fish307.com and bunches.co.uk mutate their DOM while the extraction script runs
(``NotFoundError`` from ``remove()``), and fitnessfactory.com patches a built-in
the script relies on (``TypeError``). All three had loaded and had their HTML
captured, yet were reported as failed fetches.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from piedomains.fetchers import PlaywrightFetcher

from .conftest import skip_if_no_browser

HTML = (
    "<html><body><h1>Garden supplies</h1><p>Lawn mowers, hedge trimmers and "
    "seeds delivered next day. "
    + "Compost, planters, watering cans, gloves and pruning shears in stock. " * 4
    + "</p></body></html>"
)


class _ThrowingPage:
    async def evaluate(self, script):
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


def _fetch_with_screenshot(html, shot):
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
                    return await fetcher._extract_from_page(
                        page, "https://x.test/", str(shot)
                    )
            finally:
                await browser.close()

    return asyncio.run(go())


RED, BLUE = "rgb(200, 0, 0)", "rgb(0, 0, 200)"

#: Each page renders blue at the top-left corner when left alone. The text read
#: runs before the screenshot and must leave the styles as it found them.
STYLED_PAGES = {
    # The original bug: the read deleted every <style>, so ctpost.com was captured
    # in a default serif with its logo blown up across the headlines.
    "plain": f"<style>html, body {{ background: {BLUE}; }}</style>",
    # Codex: put back after a script that the read removed, the first sheet moved
    # after the second and won.
    "order": f"<style>body {{ background: {RED}; }}</style><script>0</script>"
    f"<style>body {{ background: {BLUE}; }}</style>",
    # Codex: a sheet the page disabled came back on.
    "disabled": f"<style>body {{ background: {BLUE}; }}</style>"
    f'<style id="t">body {{ background: {RED}; }}</style>'
    "<script>document.getElementById('t').sheet.disabled = true</script>",
    # Codex: a rule the page edited at runtime reverted to the source text.
    "edited": f"<style>body {{ background: {RED}; }}</style>"
    f"<script>document.styleSheets[0].cssRules[0].style.background = '{BLUE}'"
    "</script>",
    # Codex: restyling restarted a delayed fade-in, and the page was captured blank.
    "animated": "<style>@keyframes in { from { opacity: 0 } to { opacity: 1 } }"
    f"#cover {{ position: fixed; inset: 0; background: {BLUE}; opacity: 0;"
    "animation: in 0.2s 0.65s forwards; }</style>",
}


@skip_if_no_browser()
@pytest.mark.parametrize("name", STYLED_PAGES)
def test_screenshot_shows_the_page_as_styled(tmp_path, name):
    from PIL import Image

    html = HTML.replace(
        "<body>", f'<head>{STYLED_PAGES[name]}</head><body><div id="cover"></div>'
    )
    shot = tmp_path / "shot.png"
    result = _fetch_with_screenshot(html, shot)
    assert result.success, result.error
    with Image.open(shot) as image:
        assert image.convert("RGB").getpixel((5, 5)) == (0, 0, 200)


@skip_if_no_browser()
def test_text_counts_css_hidden_text_as_before(tmp_path):
    """The read ignores page CSS, as it did when it deleted the sheets."""
    html = HTML.replace(
        "<body>",
        "<head><style>.later { display: none }</style></head><body>"
        '<p class="later">Seasonal bulbs arrive in autumn.</p>',
    )
    result = _fetch_with_screenshot(html, tmp_path / "shot.png")
    assert "seasonal bulbs" in result.text.lower()
    assert "display" not in result.text


@skip_if_no_browser()
def test_failed_screenshot_fails_the_fetch_but_keeps_the_text():
    """A failed screenshot fails the fetch and keeps the text, as on main."""
    from playwright.async_api import async_playwright

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(body=HTML, content_type="text/html"),
                )
                fetcher = PlaywrightFetcher()
                with (
                    patch.object(fetcher, "_be_polite", AsyncMock()),
                    patch.object(
                        fetcher,
                        "_capture_screenshot",
                        AsyncMock(side_effect=TimeoutError("waiting for fonts")),
                    ),
                ):
                    return await fetcher._extract_from_page(
                        page, "https://x.test/", "/tmp/unused.png"
                    )
            finally:
                await browser.close()

    result = asyncio.run(go())
    assert not result.success
    assert result.error_code == "timeout"
    assert "lawn mowers" in result.text.lower()
    assert not result.screenshot_path
