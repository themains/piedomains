"""One input's fault stays its own: in a batch, in the cache, and in the settings."""

import asyncio
import json
import os
import socket
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image
from pydantic import ValidationError

from piedomains import DataCollector, DomainClassifier
from piedomains.config import Config, configure, get_config
from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher, netsafety
from piedomains.outcomes import ErrorCode
from piedomains.urls import domain_of, is_fetchable, page_url

BAD = ["https://a..example/", "ftp://user:pw@files.example/a", "./foo/bar"]


@pytest.mark.parametrize("method", ["collect", "collect_batch"])
@pytest.mark.parametrize("check_addresses", [True, False])
def test_an_input_that_names_no_page_fails_alone(tmp_path, method, check_addresses):
    """`a..example` raised inside the archive fallback and failed its whole chunk."""
    good = "https://paper.example/"
    capture = SimpleNamespace(timestamp=datetime.now(UTC), original=good)
    html = "<p>" + "Local news and views. " * 50 + "</p>"
    before = get_config().check_addresses
    configure(check_addresses=check_addresses)
    launch = AsyncMock(side_effect=RuntimeError("net::ERR_NAME_NOT_RESOLVED"))

    class _NoBrowser:
        chromium = SimpleNamespace(launch=launch)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    try:
        with (
            patch.object(netsafety, "_resolve", side_effect=socket.gaierror("down")),
            patch("piedomains.fetch.live.async_playwright", _NoBrowser),
            patch.object(
                ArchiveFetcher, "_fetch_html", return_value=(capture, html, "")
            ),
            patch.object(ArchiveFetcher, "_screenshot", return_value=""),
        ):
            inputs = [*BAD, good] if check_addresses else BAD
            rows = getattr(DataCollector(str(tmp_path)), method)(inputs)["domains"]
    finally:
        configure(check_addresses=before)
    for row in rows[: len(BAD)]:
        assert row["error_code"] == ErrorCode.INVALID_DOMAIN.value
        assert "pw" not in row["domain"]
    if check_addresses:
        assert rows[-1]["fetch_success"], rows[-1]["error"]
    launch.assert_not_called()


def test_an_archive_lookup_refuses_it_too():
    with patch.object(ArchiveFetcher, "_fetch_html") as lookup:
        for url in BAD:
            result = asyncio.run(ArchiveFetcher("20200101").fetch_single(url))
            assert result.error_code == ErrorCode.INVALID_DOMAIN.value
    lookup.assert_not_called()


@pytest.mark.parametrize("host", ["my_site.example", "r3---sn-abc.example"])
def test_names_in_real_use_that_idna_refuses_are_hosts(host):
    assert page_url(host) == f"https://{host}/"
    assert domain_of(f"https://{host}/x") == host
    assert is_fetchable(host)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://1.1.1.1/logo.png", True),
        ("https://[2606:4700::1111]/logo.png", True),
        ("http://169.254.169.254/latest", False),
        ("http://127.0.0.1/x.png", False),
        ("http://[::1]/x.png", False),
        ("http://2130706433/", False),
        ("http://intranet/x.png", False),
    ],
)
def test_a_pages_own_requests_may_go_to_public_addresses_only(url, allowed):
    async def ask():
        page, route = AsyncMock(), AsyncMock()
        await PlaywrightFetcher()._configure_page(page)
        route.request = SimpleNamespace(url=url, resource_type="image")
        await page.route.await_args_list[0].args[1](route)
        return route.continue_.await_count == 1 and route.abort.await_count == 0

    assert asyncio.run(ask()) is allowed


def test_an_ip_address_is_still_not_a_page_to_classify():
    result = asyncio.run(PlaywrightFetcher()._address_check("https://1.1.1.1/"))
    assert result == ErrorCode.INVALID_DOMAIN.value


def test_configure_changes_everything_or_nothing():
    before = get_config().model_dump()
    with pytest.raises(ValidationError):
        configure(crawl_delay=17, http_timeout=-1)
    assert get_config().model_dump() == before


@pytest.mark.parametrize(
    "bad",
    [
        {"playwright_viewport": {}},
        {"playwright_viewport": {"width": 0, "height": 10}},
        {"suspicious_url_patterns": ["("]},
        {"http_timeout": float("inf")},
        {"crawl_delay": float("nan")},
    ],
)
def test_a_setting_that_cannot_work_is_refused(bad):
    with pytest.raises(ValidationError):
        Config(**bad)


def _writes(html, pixels, source="live", during=lambda: None):
    def fetch(url, shot):
        Path(shot).write_bytes(pixels)
        during()
        return FetchResult(
            url=url, success=True, source=source, html=html, screenshot_path=shot
        )

    return fetch


def test_overlapping_refreshes_never_serve_a_mixed_page(tmp_path):
    """Live HTML with an archived screenshot was a cache hit marked live."""
    first, second = DataCollector(str(tmp_path)), DataCollector(str(tmp_path))
    page = ["paper.example"]

    def overlap():
        with patch.object(
            second.fetcher, "fetch_both", _writes("old", b"old", "archive")
        ):
            second.collect(page, use_cache=False)

    with patch.object(
        first.fetcher, "fetch_both", _writes("new", b"new", during=overlap)
    ):
        first.collect(page, use_cache=False)
    (row,) = first.collect(page)["domains"]
    assert row["cached"] and row["source"] == "live"
    assert (tmp_path / row["text_path"]).read_text() == "new"
    assert (tmp_path / row["image_path"]).read_bytes() == b"new"
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize("damage", ["screenshot", "html", "record"])
def test_files_the_record_does_not_describe_are_a_miss(tmp_path, damage):
    collector = DataCollector(str(tmp_path))
    with patch.object(collector.fetcher, "fetch_both", _writes("new", b"new")) as _:
        collector.collect(["paper.example"])
        assert collector.collect(["paper.example"])["domains"][0]["cached"]
        html, image, record = collector._paths("paper.example")
        if damage == "screenshot":
            image.write_bytes(b"another fetch")
        elif damage == "html":
            html.write_text("another fetch")
        else:
            record.write_text(json.dumps({"fetch_success": True}))
        assert not collector.collect(["paper.example"])["domains"][0]["cached"]


def _reply(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def llm(tmp_path, monkeypatch):
    """A classifier, a collection with relative paths, and a fake provider."""
    from piedomains.llm import classifier as module

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "a.html").write_text("<p>" + "Local news and views. " * 50 + "</p>")
    Image.new("RGB", (8, 8)).save(cache / "a.png")
    monkeypatch.chdir(tmp_path)
    entry = {
        "url": "paper.example",
        "domain": "paper.example",
        "fetch_success": True,
        "text_path": "a.html",
        "image_path": "a.png",
    }
    collection = {"domains": [entry], "config": {"cache_dir": str(cache)}}
    with patch.object(module.litellm, "completion") as provider:
        facade = DomainClassifier(str(cache))
        facade.configure_llm("openai", "fake", categories=["news"])
        provider.reset_mock()
        with patch.object(facade, "collect_content", return_value=collection):
            yield facade, collection, provider


@pytest.mark.parametrize("mode", ["text", "image", "multimodal"])
def test_a_valid_reply_is_the_answer_in_every_mode(llm, mode):
    """Image and multimodal replies were parsed twice, and the second parse failed."""
    facade, _, provider = llm
    provider.return_value = _reply('{"category": "news", "confidence": 0.9}')
    (row,) = facade.classify_by_llm(["paper.example"], mode=mode)
    assert (row["category"], row["confidence"], row["error"]) == ("news", 0.9, None)
    sent = provider.call_args.kwargs["messages"][0]["content"]
    assert ("image_url" in str(sent)) == (mode != "text")


@pytest.mark.parametrize("mode", ["text", "image", "multimodal"])
def test_a_provider_failure_is_an_error_not_an_unknown_category(llm, mode):
    facade, _, provider = llm
    provider.side_effect = RuntimeError("provider is down")
    (row,) = facade.classify_by_llm(["paper.example"], mode=mode)
    assert row["category"] is None and row["categories"] == []
    assert row["error_code"] == ErrorCode.LLM_ERROR.value
    assert facade.get_llm_usage_stats()["errors"] == 1


def test_a_replayed_provider_failure_is_a_failed_row(llm):
    facade, collection, provider = llm
    provider.side_effect = RuntimeError("provider is down")
    (row,) = facade.classify_from_collection(collection, method="llm")
    assert (row["status"], row["error_code"]) == ("failed", "llm_error")


def test_image_mode_never_asks_without_an_image(llm):
    facade, collection, provider = llm
    os.remove(Path(collection["config"]["cache_dir"]) / "a.png")
    (row,) = facade.classify_by_llm(["paper.example"], mode="image")
    assert row["error_code"] == ErrorCode.MISSING_SCREENSHOT.value
    provider.assert_not_called()


def test_the_command_line_does_not_print_credentials(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "piedomains.cli", "user:hunter2@a..example"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert "no result for: a..example" in done.stderr
    assert "hunter2" not in done.stderr
