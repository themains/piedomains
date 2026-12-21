"""Failures an independent re-check of 0.17.0 reproduced."""

import asyncio
import io
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from piedomains import DataCollector, DomainClassifier
from piedomains.classify.image import ImageClassifier
from piedomains.classify.text import TextClassifier
from piedomains.config import configure, get_config
from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher, live
from piedomains.fetch.politeness import RobotsCache
from piedomains.logs import get_logger
from piedomains.urls import domain_of, is_fetchable, without_userinfo

HTML = "<p>" + "community newspaper " * 60 + "</p>"


def _answer(source):
    """A fetcher whose HTML and screenshot both say where they came from."""

    def fetch(url, shot):
        Path(shot).write_text(source)
        return FetchResult(url, True, source=source, screenshot_path=shot, html=source)

    return fetch


def _files(cache, entry):
    return [(cache / entry[k]).read_text() for k in ("text_path", "image_path")]


@pytest.mark.parametrize("last", [40, 61])
def test_a_long_host_name_is_cached(tmp_path, last):
    """File names made from the host passed the 255-byte limit; a host can have 253."""
    url = ".".join(["a" * 60] * 3 + ["b" * last, "example"])
    collector = DataCollector(str(tmp_path))
    with patch.object(collector.fetcher, "fetch_both", _answer("live")):
        (entry,) = collector.collect([url])["domains"]
        (again,) = collector.collect([url])["domains"]
    assert entry["fetch_success"], entry["error"]
    assert again["cached"]


def test_a_refresh_during_a_save_does_not_mix_the_pair(tmp_path):
    """The second refresh ran between the first one's HTML and its screenshot."""
    import threading

    first, second = DataCollector(str(tmp_path)), DataCollector(str(tmp_path))
    replace = Path.replace
    threads = []

    def race(path, target):
        if Path(target).suffix == ".png" and not threads:
            other = threading.Thread(
                target=second.collect,
                args=(["a.example"],),
                kwargs={"use_cache": False},
            )
            threads.append(other)
            other.start()
            other.join(timeout=0.5)  # blocked on the lock, where it used to finish
        return replace(path, target)

    seen = []
    save = first._save

    def saved(*args):
        entry = save(*args)
        seen.extend(_files(tmp_path, entry))
        return entry

    with (
        patch.object(first.fetcher, "fetch_both", _answer("live")),
        patch.object(second.fetcher, "fetch_both", _answer("archive")),
        patch.object(first, "_save", saved),
        patch.object(Path, "replace", race),
    ):
        first.collect(["a.example"], use_cache=False)
        threads[0].join()
    assert seen == ["live", "live"]
    (hit,) = first.collect(["a.example"])["domains"]
    assert hit["cached"] and _files(tmp_path, hit) == ["archive", "archive"]


@pytest.mark.parametrize(
    ("change", "cached"),
    [
        ({"text_path": "html/other.example.html"}, True),
        ({"source": None}, False),
        ({"date_time_collected": None}, False),
    ],
)
def test_a_hit_returns_the_files_that_were_checked(tmp_path, change, cached):
    collector = DataCollector(str(tmp_path))
    with patch.object(collector.fetcher, "fetch_both", _answer("live")):
        collector.collect(["a.example"])
        record = tmp_path / "pages" / "a.example.json"
        record.write_text(json.dumps(json.loads(record.read_text()) | change))
        (entry,) = collector.collect(["a.example"])["domains"]
    assert entry["cached"] is cached
    assert entry["text_path"] == "html/a.example.html"


def test_archive_dates_of_an_underscore_host_do_not_share_files(tmp_path):
    stems = {
        DataCollector(str(tmp_path), archive_date=date)._cache_stem(url)
        for date in ("20230101", "20240101")
        for url in ("_svc.example", "./not/a/page")
    }
    assert len(stems) == 4


@pytest.mark.parametrize("broken", ["close", "new_page"])
def test_one_page_that_cannot_open_or_close_costs_no_other(tmp_path, broken):
    configure(
        check_addresses=False,
        obey_robots=False,
        archive_fallback=False,
        crawl_delay=0,
        settle_ms=0,
        network_quiet_ms=0,
    )
    opened = []

    def new_page():
        page = AsyncMock()
        # A string, as Playwright's is; these pages are not about redirects.
        page.url = "about:blank"
        page.goto.return_value = SimpleNamespace(
            headers={"content-type": "text/html"}, status=200
        )
        page.content.return_value = HTML
        page.evaluate.side_effect = lambda js: (
            len(HTML) if "outerHTML" in js else "community newspaper " * 60
        )
        page.query_selector.return_value = None
        page.title.return_value = "Paper"
        opened.append(page)
        if len(opened) == 2:
            if broken == "new_page":
                raise RuntimeError("target closed")
            page.close.side_effect = RuntimeError("target closed")
        return page

    context = AsyncMock()
    context.new_page.side_effect = new_page
    context.close.side_effect = RuntimeError("target closed")
    play = AsyncMock()
    play.chromium.launch.return_value.new_context.return_value = context
    manager = MagicMock()
    manager.__aenter__.return_value = play
    with patch.object(live, "async_playwright", return_value=manager):
        results = asyncio.run(
            PlaywrightFetcher(max_parallel=1).fetch_batch(
                ["a.example", "b.example", "c.example"],
                [str(tmp_path / f"{i}.png") for i in range(3)],
            )
        )
    lost = broken == "new_page"
    assert [r.success for r in results] == [True, not lost, True]


@pytest.mark.parametrize(("sent", "allowed"), [(True, False), (False, True)])
def test_robots_cut_short_is_not_permission(sent, allowed):
    """A host that never answered is the fetch's error to report; one that did has rules."""

    async def serve(reader, writer):
        await reader.readline()
        if sent:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n")
            writer.write(b"User-agent: *\nDisallow: /catalog\n")
            await writer.drain()
        writer.close()

    async def check():
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        async with server:
            cache = RobotsCache(user_agent="piedomains/0", timeout=2)
            return await cache.allowed(f"http://127.0.0.1:{port}/catalog")

    assert asyncio.run(check()) is allowed


def test_every_handler_gets_a_redacted_record(caplog):
    """Only the package's own handlers redacted; a caller's received the password."""
    for name in (None, "piedomains.llm.config"):
        logger = get_logger(name)
        logger.addHandler(caplog.handler)
        try:
            logger.warning("failed: %s", "https://user:hunter2@shop.example/")
            logger.warning("failed: //user:hunter2@shop.example/")
            logger.warning(
                "failed", extra={"page": {"u": "https://u:hunter2@a.example"}}
            )
        finally:
            logger.removeHandler(caplog.handler)
    assert len(caplog.records) >= 6
    assert "hunter2" not in str([r.__dict__ for r in caplog.records])


def test_network_path_and_spaced_credentials_are_not_shown():
    assert without_userinfo("//user:hunter2@a..example/x") == "//a..example/x"
    spaced = "https://" + "user:hun ter2@shop.example/"
    assert not is_fetchable(spaced)
    assert domain_of(spaced) == "https://shop.example/"


def _capture(stamp):
    return SimpleNamespace(
        timestamp=datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    )


def test_zero_days_means_the_whole_day():
    fetcher = ArchiveFetcher("20240102", max_age_days=0)
    noon, eve = _capture("2024010212"), _capture("2024010123")
    with patch.object(fetcher, "_client") as client:
        session = client.return_value.__enter__.return_value
        session.search.return_value = [eve, noon]
        assert fetcher.find_closest_record("a.example") is noon
        session.get_memento.return_value = None
        _, _, error = fetcher._fetch_html("a.example")
        assert "would not play back" in error  # reached, so not refused as too old
        session.search.return_value = [eve]
        _, _, error = fetcher._fetch_html("a.example")
        assert "0-day limit" in error


def test_screenshots_are_asked_for_by_name(tmp_path):
    """`classify(urls, None, True, True)` meant `latest`; it must not turn on images."""
    with pytest.raises(TypeError):
        DomainClassifier(str(tmp_path)).classify(["a.example"], None, True, True)  # type: ignore[misc]


@pytest.mark.parametrize("cls", [TextClassifier, ImageClassifier])
def test_direct_classifiers_check_their_arguments(cls, tmp_path):
    with pytest.raises(ValueError, match="YYYYMMDD"):
        cls(str(tmp_path), archive_date="202411")
    with pytest.raises(TypeError, match="wrap it in a list"):
        cls(str(tmp_path)).classify("abc")


def test_the_text_model_is_given_the_host_name(tmp_path):
    from piedomains.collection import cache_stem

    url = "https://paper.example/shop"
    (tmp_path / "html").mkdir()
    (tmp_path / "html" / f"{cache_stem(url)}.html").write_text(HTML)
    classifier = TextClassifier(str(tmp_path))
    with (
        patch.object(classifier, "load_models"),
        patch.object(classifier, "_predict_text", return_value={}) as predict,
    ):
        (row,) = classifier.classify([url])
    assert predict.call_args.args[0].startswith("paper community")
    assert (row["url"], row["domain"]) == (url, "paper.example")


def test_an_allowed_host_must_be_a_host():
    for bad in ("a..example", "paper.example:443", "https://paper.example"):
        with pytest.raises(ValueError, match="allow_hosts"):
            configure(allow_hosts=[bad])
    configure(allow_hosts=["bücher.de", "10.0.0.1", "::1", "my_host"])
    assert len(get_config().allow_hosts) == 4


@pytest.mark.parametrize(
    ("status", "code"),
    [(503, "bot_blocked"), (404, "http_error"), (200, "content_type_rejected")],
)
def test_an_error_status_is_judged_before_the_content_type(tmp_path, status, code):
    """A JSON 503 was a rejected file, so archive.org was never asked."""
    configure(
        check_addresses=False, obey_robots=False, crawl_delay=0, network_quiet_ms=0
    )
    page = AsyncMock()
    page.url = "about:blank"
    page.goto.return_value = SimpleNamespace(
        headers={"content-type": "application/json"}, status=status
    )
    page.content.return_value = '<pre>{"error": "down"}</pre>'
    page.evaluate.return_value = 30
    result = asyncio.run(
        PlaywrightFetcher()._extract_from_page(
            page, "https://a.example/", str(tmp_path / "a.png")
        )
    )
    assert (result.success, result.error_code) == (False, code)


def test_every_module_logs_through_the_redacting_logger():
    src = Path(live.__file__).parents[1]
    direct = [
        path.name
        for path in src.rglob("*.py")
        if "logging.getLogger(" in path.read_text() and path.name != "logs.py"
    ]
    assert direct == []


def test_context_and_tracebacks_reach_other_handlers_redacted():
    from piedomains.logs import bind_context

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s %(page)s"))
    url = "https://user:hunter2@shop.example/"
    logger = get_logger()
    logger.addHandler(handler)
    bind_context(page=url)
    try:
        raise RuntimeError(f"could not load {url}")
    except RuntimeError:
        logger.exception("failed")
    finally:
        bind_context(page=None)
        logger.removeHandler(handler)
    assert "could not load https://***@shop.example/" in stream.getvalue()
    assert "hunter2" not in stream.getvalue()


def test_a_zero_day_window_searches_the_whole_day():
    configure(archive_window_days=0)
    fetcher = ArchiveFetcher("20240102")
    with patch.object(fetcher, "_client") as client:
        search = client.return_value.__enter__.return_value.search
        search.return_value = []
        fetcher.find_closest_record("a.example")
    asked = search.call_args.kwargs
    assert asked["from_date"] <= _capture("2024010200").timestamp
    assert _capture("2024010223").timestamp < asked["to_date"]
    assert asked["to_date"] < _capture("2024010300").timestamp


@pytest.mark.parametrize("collect", ["collect", "collect_batch"])
def test_two_first_fetches_of_a_page_share_the_copy_saved_first(tmp_path, collect):
    """The slower caller overwrote the files under the faster one's entry."""
    slow, fast = DataCollector(str(tmp_path)), DataCollector(str(tmp_path))
    saved = []

    def slow_fetch(url, shot):
        saved.extend(fast.collect(["a.example"])["domains"])  # finishes meanwhile
        return _answer("archive")(url, shot)

    async def slow_batch(urls, shots):
        return [slow_fetch(u, s) for u, s in zip(urls, shots, strict=True)]

    with (
        patch.object(fast.fetcher, "fetch_both", _answer("live")),
        patch.object(slow.fetcher, "fetch_both", slow_fetch),
        patch.object(slow.fetcher, "fetch_batch", slow_batch),
    ):
        (late,) = getattr(slow, collect)(["a.example"])["domains"]
    for entry in (*saved, late):
        assert entry["source"] == "live"
        assert _files(tmp_path, entry) == ["live", "live"]
