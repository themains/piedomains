"""What a fetch must not do: request internal addresses for a page, leak credentials,
or parse an oversized archived page."""

import asyncio
import logging
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar
from unittest.mock import patch

from piedomains.config import configure, get_config
from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher
from piedomains.logs import _RedactFilter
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
    def test_user_and_password_are_replaced(self):
        record = logging.LogRecord(
            "piedomains",
            logging.WARNING,
            __file__,
            1,
            "fetch failed for %s",
            ("https://user:hunter2@shop.example/x",),
            None,
        )
        _RedactFilter().filter(record)
        self.assertEqual(
            record.getMessage(), "fetch failed for https://***@shop.example/x"
        )

    def test_a_plain_url_is_untouched(self):
        record = logging.LogRecord(
            "piedomains",
            logging.INFO,
            __file__,
            1,
            "see https://shop.example/a@b",
            (),
            None,
        )
        _RedactFilter().filter(record)
        self.assertEqual(record.getMessage(), "see https://shop.example/a@b")


class TestAnOversizedArchivedPageIsNotParsed(unittest.TestCase):
    def test_it_is_too_large(self):
        _restore(self, "max_page_bytes")
        configure(max_page_bytes=1000)
        page = "<html><body><p>" + "word " * 1000 + "</p></body></html>"
        with (
            patch.object(
                ArchiveFetcher, "_fetch_html", return_value=(object(), page, "")
            ),
            patch(
                "piedomains.extract.text.TextProcessor.process_html_to_text"
            ) as parse,
        ):
            out = run(ArchiveFetcher("20260101").fetch_single("https://shop.example/"))
        self.assertEqual(out.error_code, ErrorCode.CONTENT_TOO_LARGE.value)
        parse.assert_not_called()
