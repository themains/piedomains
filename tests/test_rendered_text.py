"""In-page text extraction must not cost a page whose HTML was already captured.

fish307.com and bunches.co.uk mutate their DOM while the extraction script runs
(``NotFoundError`` from ``remove()``), and fitnessfactory.com patches a built-in
the script relies on (``TypeError``). All three had loaded and had their HTML
captured, yet were reported as failed fetches.
"""

import asyncio
from unittest.mock import AsyncMock, patch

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


@skip_if_no_browser()
def test_screenshot_keeps_the_page_styles(tmp_path):
    """The screenshot must be taken before text extraction edits the page.

    The extraction script deletes <style> elements, and the screenshot used to be
    taken after it, so ctpost.com was captured in a default serif with its logo
    blown up across the headlines.
    """
    from PIL import Image
    from playwright.async_api import async_playwright

    styled = HTML.replace(
        "<body>",
        "<head><style>html, body { background: rgb(200, 0, 0); }</style></head><body>",
    )
    shot = tmp_path / "shot.png"

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(body=styled, content_type="text/html"),
                )
                fetcher = PlaywrightFetcher()
                with patch.object(fetcher, "_be_polite", AsyncMock()):
                    return await fetcher._extract_from_page(
                        page, "https://x.test/", str(shot)
                    )
            finally:
                await browser.close()

    result = asyncio.run(go())
    assert result.success, result.error
    with Image.open(shot) as image:
        assert image.convert("RGB").getpixel((5, 5)) == (200, 0, 0)


@skip_if_no_browser()
def test_failed_screenshot_fails_the_fetch_but_keeps_the_text():
    """A failed screenshot still fails the fetch, but keeps the text, as on main."""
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


@skip_if_no_browser()
def test_screenshot_leaves_the_page_unmodified(tmp_path):
    """Playwright's default caret hiding writes style="" onto inputs.

    The text is read after the screenshot, so a stylesheet keyed on that attribute
    (Codex's probe: ``input[style] ~ main { display: none }``) changed what was
    extracted, 31 words to 1.
    """
    from playwright.async_api import async_playwright

    page_html = HTML.replace("<body>", '<body><input id="q">')

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                await page.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(
                        body=page_html, content_type="text/html"
                    ),
                )
                fetcher = PlaywrightFetcher()
                with patch.object(fetcher, "_be_polite", AsyncMock()):
                    await fetcher._extract_from_page(
                        page, "https://x.test/", str(tmp_path / "shot.png")
                    )
                return await page.evaluate(
                    "document.getElementById('q').getAttribute('style')"
                )
            finally:
                await browser.close()

    assert asyncio.run(go()) is None
