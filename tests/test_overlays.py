"""Fixed overlays must not become the page's text.

Six Hearst papers (ctpost.com, timesunion.com, ...) reduced to one identical
52-word privacy notice pinned to the bottom of the window, and the model labeled
that one text six different ways. Consent handling cannot answer a notice with
nothing to press, so the fetcher marks notices drawn fixed over the page, the
screenshot hides them and extraction drops them.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from lxml.html import document_fromstring

from piedomains.extract.text import TextProcessor, drop_overlays, neutralize_marks
from piedomains.fetch import PlaywrightFetcher
from piedomains.fetch.consent import OVERLAY_ATTR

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


def test_doctype_survives_dropping_a_mark():
    """The legacy extractor reads a missing doctype as the word "html"."""
    out = drop_overlays(f"<!DOCTYPE html>{page(f' {OVERLAY_ATTR}')}")
    assert out.lower().startswith("<!doctype html>")


def test_the_attribute_name_in_prose_is_not_a_mark():
    html = (
        "<!DOCTYPE html><html><body><p>Our docs for "
        f"<code>{OVERLAY_ATTR}</code> explain it.</p></body></html>"
    )
    assert drop_overlays(html) is html


def test_archive_renames_marks_the_parser_would_see():
    """A quoted ">" or an upper-case name must not let a site-written mark through."""
    for tag in (
        f'<main title="a>b" {OVERLAY_ATTR}>',
        f"<main {OVERLAY_ATTR.upper()}>",
    ):
        html = page().replace("<main>", tag)
        # The parser sees the mark, so left alone it would hide the page.
        assert (
            "bridgeport" not in TextProcessor.extract_text(drop_overlays(html)).lower()
        )
        cleaned = neutralize_marks(html)
        assert not document_fromstring(cleaned).xpath(f"//*[@{OVERLAY_ATTR}]")


def _fetch(html: str, **settings):
    from playwright.async_api import async_playwright

    from piedomains.config import get_config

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
                fetcher.config = get_config().model_copy(update=settings)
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
    """Some sites render everything inside one fixed full-screen element.

    Prose, not links, and worded like a notice, so only the half-page guard
    protects it.
    """
    prose = "".join(
        f"<p>Clinic {i} explains how patient privacy and consent work in practice.</p>"
        for i in range(20)
    )
    html = (
        "<html><body>"
        f'<div style="position: fixed; inset: 0; overflow: auto">{prose}</div>'
        "</body></html>"
    )
    result = _fetch(html)
    assert result.success, result.error
    assert OVERLAY_ATTR not in result.html
    assert "clinic 7" in TextProcessor.process_html_to_text(result.html).lower()


@skip_if_no_browser()
def test_fixed_content_that_is_not_a_notice_is_not_marked():
    """ctlottery.org draws its jackpot and winning numbers in a fixed panel."""
    panel = (
        '<div style="position: fixed; right: 0; top: 0">$126 Million Est. Jackpot. '
        "Next Drawing: Monday. Winning numbers 3 19 60 69 19.</div>"
    )
    result = _fetch(page().replace("<main>", panel + "<main>"))
    assert result.success, result.error
    assert OVERLAY_ATTR not in result.html


@skip_if_no_browser()
def test_fixed_element_that_is_itself_a_link_is_not_marked():
    """It has no <a> descendants, so it used to count as zero link text."""
    link = (
        '<a href="/settings" style="position: fixed; top: 0">Review your cookie '
        "and privacy settings for this site</a>"
    )
    result = _fetch(page().replace("<main>", link + "<main>"))
    assert result.success, result.error
    assert OVERLAY_ATTR not in result.html


@skip_if_no_browser()
def test_fixed_navigation_is_not_marked():
    """Navigation with a privacy link is not a notice; it is mostly links."""
    nav = "".join(f'<a href="/{w}">{w}</a> ' for w in ("Home", "Products", "Privacy"))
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
    assert "home products privacy" in TextProcessor.process_html_to_text(result.html)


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


@skip_if_no_browser()
def test_page_written_marks_are_ignored_with_dismissal_off():
    """Off, nothing is marked, but extraction still drops marks: the site's own."""
    result = _fetch(
        page().replace("<main>", f"<main {OVERLAY_ATTR}>"), dismiss_consent=False
    )
    assert result.success, result.error
    assert OVERLAY_ATTR not in result.html
    # Off, the notice is not marked either, so it can still win extraction; what
    # matters is that the site's mark no longer removes <main>.
    assert "Bridgeport" in drop_overlays(result.html)


@skip_if_no_browser()
def test_a_page_re_adding_the_mark_after_marking_cannot_hide_content():
    """The published name is public, so a script can keep putting it on <main>."""
    script = (
        "<script>setInterval(() => document.querySelector('main')"
        f".setAttribute('{OVERLAY_ATTR}', ''), 50);</script>"
    )
    html = (
        page()
        .replace("</body>", script + "</body>")
        .replace(
            'class="left x100 z1007 bottom fix"',
            'class="left x100 z1007 bottom fix" style="position: fixed; bottom: 0"',
        )
    )
    result = _fetch(html)
    assert result.success, result.error
    assert result.html.count(OVERLAY_ATTR) == 1  # the notice, not <main>
    text = TextProcessor.process_html_to_text(result.html)
    assert "bridgeport" in text
    assert "we use technologies" not in text


def test_marks_in_an_archived_page_are_ignored():
    """Nothing marks archived captures, so a mark there was written by the site."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from piedomains.fetch import ArchiveFetcher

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


@skip_if_no_browser()
def test_title_words_count_toward_the_live_word_floor():
    """26 body words plus 6 title words clear a 30-word floor, as the classifier counts."""
    body = " ".join(f"word{i}" for i in range(26))
    html = (
        "<html><head><title>Harbor ferry schedules and ticket prices</title></head>"
        f"<body><p>{body}</p></body></html>"
    )
    result = _fetch(html, min_tokens=30)
    assert result.success, result.error
    assert result.error_code != "thin_content"
    assert result.html
