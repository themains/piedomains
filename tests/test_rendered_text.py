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
