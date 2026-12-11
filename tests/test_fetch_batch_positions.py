"""PlaywrightFetcher.fetch_batch pairs each input with its own result and path."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

from piedomains.fetchers import FetchResult, PlaywrightFetcher


class _Context:
    async def new_page(self):
        return object()

    async def close(self):
        pass


class _Browser:
    async def new_context(self, **_):
        return _Context()

    async def close(self):
        pass


class _Chromium:
    async def launch(self, **_):
        return _Browser()


class _Playwright:
    chromium = _Chromium()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False


async def _extract(page, url, screenshot_path):
    Path(screenshot_path).write_bytes(url.encode())
    return FetchResult(url=url, success=True, screenshot_path=screenshot_path)


def _run(urls, paths, refused=()):
    fetcher = PlaywrightFetcher(max_parallel=2)

    async def address_check(url):
        return "private_address" if url in refused else None

    async def recover(fetched, _paths):
        return fetched

    with (
        patch("piedomains.fetchers.async_playwright", lambda: _Playwright()),
        patch.object(fetcher, "_address_check", address_check),
        patch.object(fetcher, "_validate_url_offline", return_value=(True, "")),
        patch.object(fetcher, "_validate_url_security", return_value=(True, "")),
        patch.object(fetcher, "_robots_allow", AsyncMock(return_value=True)),
        patch.object(fetcher, "_configure_page", AsyncMock()),
        patch.object(fetcher, "_extract_from_page", _extract),
        patch.object(fetcher, "_recover_batch", recover),
    ):
        return asyncio.run(fetcher.fetch_batch(urls, [str(p) for p in paths]))


def test_two_spellings_of_one_page_each_get_their_own_screenshot(tmp_path):
    paths = [tmp_path / "first.png", tmp_path / "second.png"]
    results = _run(["a.example", "https://a.example"], paths)
    assert [r.screenshot_path for r in results] == [str(p) for p in paths]
    assert all(p.exists() for p in paths)


def test_results_come_back_in_input_order_when_one_is_refused(tmp_path):
    from piedomains.urls import page_url

    urls = ["https://ok.example", "https://refused.example", "https://also.example"]
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    results = _run(urls, paths, refused={page_url("https://refused.example")})
    assert [r.url for r in results] == [page_url(u) for u in urls]
    assert [r.success for r in results] == [True, False, True]


def test_a_name_that_does_not_resolve_is_tried_on_the_archive(tmp_path):
    """The address check returned dns_error before the archive fallback could run."""
    from piedomains.fetchers import ArchiveFetcher

    archived = FetchResult(url="https://gone.example", success=True, source="archive")
    fetcher = PlaywrightFetcher(max_parallel=1)

    async def address_check(url):
        return "dns_error" if "gone" in url else None

    with (
        patch.object(fetcher, "_address_check", address_check),
        patch.object(ArchiveFetcher, "fetch_single", AsyncMock(return_value=archived)),
    ):
        single = asyncio.run(fetcher.fetch_single("https://gone.example"))
        batch = asyncio.run(
            fetcher.fetch_batch(["https://gone.example"], [str(tmp_path / "g.png")])
        )
    assert single.source == "archive" and single.success
    assert [r.source for r in batch] == ["archive"]
