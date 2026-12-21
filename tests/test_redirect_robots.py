"""A page that redirects is judged by the robots.txt of where it lands.

wunderland.com redirects to new.wunderland.com, whose robots.txt is ``Disallow: /``.
Chromium follows a server redirect by itself, so only the first host's rules were
asked, and the page that robots.txt forbids was read and classified.
"""

import asyncio
from unittest.mock import AsyncMock, patch

from piedomains.fetch import PlaywrightFetcher
from piedomains.outcomes import ErrorCode

from .conftest import skip_if_no_browser

PAGE = (
    "<html><head><title>Ferry schedules</title></head><body><p>"
    + "Harbor ferry timetables, fares and seasonal routes for island visitors. " * 5
    + "</p></body></html>"
)


def _land(allowed, refused=None):
    """Load a page on one loopback port that 302s to another; ``allowed`` decides robots.

    Real servers, because Playwright does not follow a redirect from ``route.fulfill``.
    Two ports are two origins, as two hosts would be.
    """
    from playwright.async_api import async_playwright

    async def serve_page(reader, writer):
        while (await reader.readline()) not in (b"\r\n", b"\n", b""):
            pass
        body = PAGE.encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()

    async def go():
        target = await asyncio.start_server(serve_page, "127.0.0.1", 0)
        landing = f"http://127.0.0.1:{target.sockets[0].getsockname()[1]}/home"

        async def serve_redirect(reader, writer):
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass
            writer.write(
                f"HTTP/1.1 302 Found\r\nLocation: {landing}\r\n"
                "Content-Length: 0\r\nConnection: close\r\n\r\n".encode()
            )
            await writer.drain()
            writer.close()

        start = await asyncio.start_server(serve_redirect, "127.0.0.1", 0)
        first = f"http://127.0.0.1:{start.sockets[0].getsockname()[1]}/"
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                page = await browser.new_page()
                fetcher = PlaywrightFetcher()
                robots = AsyncMock(side_effect=lambda url: allowed(url, landing))
                guard = AsyncMock(side_effect=lambda url, **_: refused)
                with (
                    patch.object(fetcher, "_be_polite", AsyncMock()),
                    patch.object(fetcher, "_robots_allow", robots),
                    patch.object(fetcher, "_address_check", guard),
                ):
                    result = await fetcher._extract_from_page(page, first)
                return result, [c.args[0] for c in robots.await_args_list], landing
            finally:
                await browser.close()
                start.close()
                target.close()

    return asyncio.run(go())


@skip_if_no_browser()
def test_a_redirect_to_a_disallowed_page_is_not_used():
    result, asked, landing = _land(lambda url, landing: url != landing)
    assert not result.success
    assert result.error_code == ErrorCode.ROBOTS_BLOCKED.value
    assert result.html == "" and result.text == ""
    assert asked == [landing]


@skip_if_no_browser()
def test_a_redirect_to_an_allowed_page_is_used():
    result, asked, landing = _land(lambda url, landing: True)
    assert result.success, result.error
    assert "ferry" in result.text.lower()
    # Asked after navigating and again before the HTML is kept (a script can redirect
    # in between); the second is a cache hit.
    assert asked == [landing, landing]


@skip_if_no_browser()
def test_a_redirect_to_a_refused_address_is_dropped_without_asking_its_robots():
    result, asked, _ = _land(lambda url, landing: True, refused="private_address")
    assert not result.success
    assert result.error_code == "private_address"
    assert result.html == "" and result.text == ""
    assert asked == []
