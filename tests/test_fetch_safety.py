"""What a fetch must not do: request internal addresses for a page, leak credentials,
or parse an oversized archived page."""

import asyncio
import contextlib
import io
import json
import logging
import threading
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from piedomains.config import configure, get_config
from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher
from piedomains.logs import bind_context, configure_logging, redact
from piedomains.outcomes import ErrorCode

from .conftest import skip_if_no_browser


def run(coro):
    return asyncio.run(coro)


def _restore(test, *names):
    original = {n: getattr(get_config(), n) for n in names}
    test.addCleanup(configure, **original)


class _Server(BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []
    port: ClassVar[int] = 0

    def do_GET(self):
        type(self).hits.append(self.path)
        if self.path == "/page":
            # The page is on an allowed host; its image is on a loopback address that
            # is not. Same server, two names.
            body = (
                f'<html><body><img src="http://127.0.0.1:{self.port}/secret">'
                "<p>" + "word " * 60 + "</p></body></html>"
            ).encode()
        else:
            body = b"secret"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@skip_if_no_browser()
class TestThePagesOwnRequestsAreChecked(unittest.TestCase):
    def test_an_embedded_internal_address_is_not_requested(self):
        _Server.hits = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
        _Server.port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        _restore(
            self, "check_addresses", "allow_hosts", "archive_fallback", "crawl_delay"
        )
        configure(
            check_addresses=True,
            allow_hosts=["localhost"],
            archive_fallback=False,
            crawl_delay=0,
        )
        result = run(
            PlaywrightFetcher().fetch_single(f"http://localhost:{_Server.port}/page")
        )
        self.assertTrue(result.success, result.error)
        self.assertIn("/page", _Server.hits)
        self.assertNotIn("/secret", _Server.hits)


def _blocked(url):
    return FetchResult(
        url=url,
        success=False,
        error="challenge page",
        error_code=ErrorCode.BOT_BLOCKED.value,
    )


class TestWhatIsNotSentToArchiveOrg(unittest.TestCase):
    def _fallback(self, url):
        with patch.object(ArchiveFetcher, "fetch_single") as archive:
            out = run(PlaywrightFetcher()._archive_fallback(_blocked(url)))
        return archive, out

    def test_a_url_with_credentials_stays_here(self):
        archive, out = self._fallback("https://user:hunter2@shop.example/")
        archive.assert_not_called()
        self.assertEqual(out.error_code, ErrorCode.BOT_BLOCKED.value)

    def test_an_allow_listed_internal_host_stays_here(self):
        _restore(self, "allow_hosts")
        configure(allow_hosts=["wiki.internal.example"])
        archive, _ = self._fallback("https://wiki.internal.example/")
        archive.assert_not_called()

    def test_an_ordinary_public_url_still_falls_back(self):
        archive, _ = self._fallback("https://shop.example/")
        archive.assert_called_once()


class TestCredentialsAreRedactedInLogs(unittest.TestCase):
    def _lines(self, log, style="default"):
        """What configure_logging's own console handler writes."""
        self.addCleanup(configure_logging, force_reconfigure=True)
        self.addCleanup(bind_context, owner=None)
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            configure_logging(console_format=style, force_reconfigure=True)
            log(logging.getLogger("piedomains"))
        return stream.getvalue()

    def test_user_and_password_are_replaced(self):
        out = self._lines(
            lambda log: log.warning("failed: %s", "https://user:hunter2@shop.example/x")
        )
        self.assertIn("failed: https://***@shop.example/x", out)

    def test_every_part_of_a_line_is_covered(self):
        url = "https://user:hunter2@shop.example/x"

        def log(logger):
            bind_context(owner=url)
            try:
                raise RuntimeError(url)
            except RuntimeError:
                logger.exception("failed", extra={"domain": url})
            logger.warning("failed: user:hunter2@shop.example")
            logger.warning("failed: https://user:hunt@hunter2@shop.example/")
            logger.warning("""failed: https://user:hu'n"hunter2@shop.example/""")
            logger.warning("""failed: user:hu'n"hunter2@shop.example""")
            logger.warning("failed", extra={"pages": [{"url": url}]})

        for style in ("json", "default"):
            with self.subTest(style=style):
                out = self._lines(log, style)
                self.assertNotIn("hunter2", out)
                self.assertIn("***@shop.example", out)
                if style == "json":
                    (first, *_) = [json.loads(line) for line in out.splitlines()]
                    self.assertEqual(first["domain"], "https://***@shop.example/x")

    def test_a_plain_url_is_untouched(self):
        for text in (
            "see https://shop.example/a@b",
            "no file html/paper.example@20100101.html",
            "ask reader@shop.example",
        ):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)


class TestAnOversizedArchivedPageIsNotParsed(unittest.TestCase):
    def test_it_is_too_large(self):
        _restore(self, "max_page_bytes")
        configure(max_page_bytes=1000)
        page = "<html><body><p>" + "word " * 1000 + "</p></body></html>"
        with (
            patch.object(
                ArchiveFetcher,
                "_fetch_html",
                return_value=(
                    SimpleNamespace(timestamp=datetime(2026, 1, 1)),
                    page,
                    "",
                ),
            ),
            patch("piedomains.extract.text.TextProcessor.page_texts") as parse,
        ):
            out = run(ArchiveFetcher("20260101").fetch_single("https://shop.example/"))
        self.assertEqual(out.error_code, ErrorCode.CONTENT_TOO_LARGE.value)
        parse.assert_not_called()


class TestUrlsAreLoggedWithoutTheirQuery(unittest.TestCase):
    """A query can carry a token; no log line needs it."""

    def test_for_log_keeps_scheme_host_and_path_only(self):
        from piedomains.urls import for_log

        cases = {
            "https://example.org/p?token=S": "https://example.org/p",
            "https://example.org/p?a=1&token=S": "https://example.org/p",
            "https://8.8.8.8/p?token=S": "https://8.8.8.8/p",
            "https://[2606:4700::1111]/?token=S": "https://[2606:4700::1111]/",
            "https://example.org/a(b)?q=x'yS": "https://example.org/a(b)",
            "https://u:p@x.org:8080/a?b=1#f": "https://x.org:8080/a",
            "https://example.org/a%3Fb": "https://example.org/a%3Fb",
            "example.org/p?token=S": "example.org/p",
            "https://[bad/p?token=S": "https://[bad/p",
            "example.org": "example.org",
            "user:hunter2@a..example/p?x": "a..example/p",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(for_log(text), expected)

    def test_credentials_redaction_costs_linear_time(self):
        import time

        n = 200_000
        for text in ("https://example.org/" + "a." * n, "a." * n + "://x"):
            with self.subTest(text=text[:20]):
                started = time.perf_counter()
                redact(text)
                self.assertLess(time.perf_counter() - started, 1.0)


def test_no_log_line_interpolates_a_raw_url():
    """Every URL a log line names goes through urls.for_log or urls.domain_of."""
    import ast
    from pathlib import Path

    import piedomains

    url_names = {"url", "href", "final_url", "normalized_url", "captured"}
    offenders = []
    for path in Path(piedomains.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logger"
            ):
                continue
            for arg in ast.walk(node):
                if isinstance(arg, ast.FormattedValue):
                    value = arg.value
                    name = (
                        value.attr
                        if isinstance(value, ast.Attribute)
                        else getattr(value, "id", None)
                    )
                    if name in url_names:
                        offenders.append(f"{path.name}:{arg.lineno}")
    assert not offenders, offenders
