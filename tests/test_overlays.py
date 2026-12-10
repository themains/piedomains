"""Fixed overlays must not become the page's text.

Six Hearst papers (ctpost.com, timesunion.com, ...) reduced to one identical
52-word privacy notice pinned to the bottom of the window, and the model labeled
that one text six different ways. The fetcher marks elements drawn fixed over
the page; extraction drops them.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from piedomains.fetchers import PlaywrightFetcher
from piedomains.text_processor import OVERLAY_ATTR, TextProcessor, drop_overlays

from .conftest import skip_if_no_browser

NOTICE = (
    "We use technologies that provide information about your interactions with "
    "this site to others for functionality, analytics, targeted advertising, and "
    "other purposes. Learn more in our Privacy Notice. You agree that your use of "
    "this website and the services is governed by the Terms of Use."
)

# A homepage of headline lists, as the Hearst sites serve it: no paragraphs, so
# trafilatura's article finder has nothing but the notice to choose.
HEADLINES = "".join(
    f'<article><h3><a href="/{i}">Officer {i} suspended over force incident in '
    f"Bridgeport, will be promoted to detective</a></h3></article>"
    for i in range(40)
)


def page(notice_attrs: str = "") -> str:
    return (
        "<html><head><title>Local news</title></head><body>"
        f"<main>{HEADLINES}</main>"
        f'<div class="left x100 z1007 bottom fix"{notice_attrs}><div>{NOTICE}</div></div>'
        "</body></html>"
    )


def test_unmarked_homepage_extracts_as_the_notice():
    """The failure being fixed, so the fixture is known to reproduce it."""
    text = TextProcessor.extract_text(page())
    assert "we use technologies" in text.lower()
    assert "bridgeport" not in text.lower()


def test_marked_notice_is_dropped_and_headlines_remain():
    text = TextProcessor.extract_text(page(f" {OVERLAY_ATTR}"))
    assert "we use technologies" not in text.lower()
    assert "bridgeport" in text.lower()


def test_html_without_marks_is_returned_untouched():
    html = page()
    assert drop_overlays(html) is html


def test_text_after_a_marked_element_is_kept():
    html = (
        f"<html><body><p>before <span {OVERLAY_ATTR}>banner</span> after</p>"
        "</body></html>"
    )
    out = drop_overlays(html)
    assert "banner" not in out
    assert "before" in out and "after" in out


def _fetch(html: str):
    from playwright.async_api import async_playwright

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                tab = await browser.new_page()
                await tab.route(
                    "https://x.test/**",
                    lambda route: route.fulfill(body=html, content_type="text/html"),
                )
                fetcher = PlaywrightFetcher()
                with patch.object(fetcher, "_be_polite", AsyncMock()):
                    return await fetcher._extract_from_page(tab, "https://x.test/")
            finally:
                await browser.close()

    return asyncio.run(go())


@skip_if_no_browser()
def test_fetcher_marks_a_fixed_notice_and_classifier_text_skips_it():
    html = page().replace(
        'class="left x100 z1007 bottom fix"',
        'class="left x100 z1007 bottom fix" style="position: fixed; bottom: 0"',
    )
    result = _fetch(html)
    assert result.success, result.error
    assert result.html.count(OVERLAY_ATTR) == 1
    text = TextProcessor.process_html_to_text(result.html)
    assert "we use technologies" not in text
    assert "bridgeport" in text


@skip_if_no_browser()
def test_fixed_container_holding_the_whole_site_is_not_marked():
    """Some sites render everything inside one fixed full-screen element."""
    html = (
        "<html><body>"
        f'<div style="position: fixed; inset: 0; overflow: auto">{HEADLINES}</div>'
        "</body></html>"
    )
    result = _fetch(html)
    assert result.success, result.error
    assert OVERLAY_ATTR not in result.html
    assert "bridgeport" in TextProcessor.process_html_to_text(result.html)


@skip_if_no_browser()
def test_fixed_navigation_is_not_marked():
    """korg.com's fixed nav sidebar is most of its text; dropping it left one word."""
    nav = "".join(f'<a href="/{w}">{w}</a> ' for w in ("Home", "Products", "Store"))
    html = (
        page()
        .replace(
            "<main>",
            f'<nav style="position: fixed; left: 0; top: 0; height: 100%">{nav}</nav><main>',
        )
        .replace(
            'class="left x100 z1007 bottom fix"',
            'class="left x100 z1007 bottom fix" style="position: fixed; bottom: 0"',
        )
    )
    result = _fetch(html)
    assert result.success, result.error
    assert result.html.count(OVERLAY_ATTR) == 1
    assert "home products store" in TextProcessor.process_html_to_text(result.html)


@skip_if_no_browser()
def test_marks_written_by_the_page_are_ignored():
    """A site must not be able to hide its own content by pre-marking it."""
    html = (
        page()
        .replace("<main>", f"<main {OVERLAY_ATTR}>")
        .replace(
            'class="left x100 z1007 bottom fix"',
            'class="left x100 z1007 bottom fix" style="position: fixed; bottom: 0"',
        )
    )
    result = _fetch(html)
    assert result.success, result.error
    assert result.html.count(OVERLAY_ATTR) == 1  # the notice, not <main>
    assert "bridgeport" in TextProcessor.process_html_to_text(result.html)


def test_marks_in_an_archived_page_are_ignored():
    """Nothing marks archived captures, so a mark there was written by the site."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from piedomains.fetchers import ArchiveFetcher

    html = page().replace("<main>", f"<main {OVERLAY_ATTR}>")
    record = SimpleNamespace(
        timestamp=datetime(2020, 1, 1, tzinfo=UTC),
        original="http://x.test/",
        status_code=200,
        mimetype="text/html",
    )
    with patch.object(ArchiveFetcher, "_fetch_html", return_value=(record, html, "")):
        result = asyncio.run(ArchiveFetcher("20200101").fetch_single("https://x.test"))
    assert OVERLAY_ATTR not in result.html
