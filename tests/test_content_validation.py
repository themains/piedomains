"""What is refused as not a web page: from the URL before any request, from the response after.

Domains on TLDs that look like extensions (``.app``, ``.run``, ``.dmg``) were rejected
as executable downloads before any fetch. A bare domain names a site; only a path can
name a file.
"""

import asyncio
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

from piedomains.config import Config
from piedomains.fetch.content_checks import response_refusal, url_refusal
from piedomains.outcomes import ErrorCode

from .conftest import skip_if_no_browser


class TestExtensionCheck(unittest.TestCase):
    def test_bare_domains_on_extension_like_tlds_are_allowed(self):
        for url in ("pornpics.app", "cnn.com", "https://rabbit.run", "x.dmg"):
            with self.subTest(url=url):
                self.assertIsNone(url_refusal(url, Config()))

    def test_file_paths_are_still_blocked(self):
        for url in (
            "https://example.com/setup.exe",
            "https://pornpics.app/installer.app",
            "https://example.com/tool.run?x=1",
        ):
            with self.subTest(url=url):
                self.assertIsNotNone(url_refusal(url, Config()))

    def test_extension_checks_ignore_case(self):
        self.assertIsNotNone(url_refusal("https://example.com/SETUP.EXE", Config()))


class TestResponseCheck(unittest.TestCase):
    def test_pages_pass(self):
        for headers in (
            {"content-type": "text/html; charset=utf-8"},
            {"content-type": "application/xhtml+xml"},
            {},  # no Content-Type: the browser sniffs it as HTML
        ):
            with self.subTest(headers=headers):
                self.assertIsNone(response_refusal(headers, Config()))

    def test_other_types_are_rejected(self):
        for ctype in ("application/json", "image/png", "application/pdf"):
            with self.subTest(ctype=ctype):
                refused = response_refusal({"content-type": ctype}, Config())
                self.assertIsNotNone(refused)
                self.assertEqual(refused[0], ErrorCode.CONTENT_TYPE_REJECTED)

    def test_a_page_over_the_limit_is_too_large(self):
        config = Config(**{"max_page_bytes": 1000})
        headers = {"content-type": "text/html", "content-length": "1001"}
        refused = response_refusal(headers, config)
        self.assertIsNotNone(refused)
        self.assertEqual(refused[0], ErrorCode.CONTENT_TOO_LARGE)
        headers["content-length"] = "1000"
        self.assertIsNone(response_refusal(headers, config))

    def test_switching_validation_off_allows_everything(self):
        config = Config(**{"enable_content_validation": False})
        self.assertIsNone(url_refusal("https://example.com/setup.exe", config))
        self.assertIsNone(response_refusal({"content-type": "image/png"}, config))


_PAGE = b"<html><body><p>" + b"word " * 60 + b"</p></body></html>"
_ROUTES = {
    "/page": ("text/html", {}, _PAGE),
    "/data": ("application/json", {}, b'{"a": 1}'),
    "/file": ("text/html", {"Content-Disposition": "attachment; filename=x"}, _PAGE),
    # Chunked, so there is no Content-Length to read: only the loaded page tells.
    "/big": ("text/html", {"Transfer-Encoding": "chunked"}, _PAGE * 400),
    # Reports its own size as 1 to any script that asks.
    "/liar": (
        "text/html",
        {"Transfer-Encoding": "chunked"},
        b"<html><head><script>Object.defineProperty(Element.prototype, 'outerHTML',"
        b" {get() { return 'x'; }});</script></head><body><p>"
        + b"word " * 60_000
        + b"</p></body></html>",
    ),
}


# A server error with a page that would otherwise pass every content check.
_ROUTES["/broken"] = _ROUTES["/maintenance"] = _ROUTES["/page"]
_STATUS = {"/broken": 500, "/maintenance": 503}


class _Server(BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []

    def _answer(self):
        type(self).hits.append(f"{self.command} {self.path}")
        if self.path not in _ROUTES:
            self.send_response(404)
            self.end_headers()
            return
        ctype, extra, body = _ROUTES[self.path]
        self.send_response(_STATUS.get(self.path, 200))
        self.send_header("Content-Type", ctype)
        for name, value in extra.items():
            self.send_header(name, value)
        chunked = extra.get("Transfer-Encoding") == "chunked"
        if not chunked:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "GET":
            return
        if chunked:
            self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
        else:
            self.wfile.write(body)

    def do_GET(self):
        self._answer()

    def do_HEAD(self):
        self._answer()

    def log_message(self, format, *args):
        pass


@skip_if_no_browser()
class TestTheBrowserResponseDecides(unittest.TestCase):
    """The page is requested once, by the browser, and judged from that response."""

    def setUp(self):
        from piedomains.config import configure, get_config

        _Server.hits = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        keys = ("check_addresses", "archive_fallback", "crawl_delay")
        original = {k: getattr(get_config(), k) for k in keys}
        self.addCleanup(configure, **original)
        # A loopback server needs the address guard off; a refusal must not be
        # recovered from archive.org over the network.
        configure(check_addresses=False, archive_fallback=False, crawl_delay=0)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _fetch(self, path):
        from piedomains.fetch import PlaywrightFetcher

        return asyncio.run(PlaywrightFetcher().fetch_single(self.base + path))

    def test_a_page_is_read_with_no_request_ahead_of_the_browser(self):
        result = self._fetch("/page")
        self.assertTrue(result.success, result.error)
        self.assertNotIn("HEAD /page", _Server.hits)
        self.assertEqual(_Server.hits.count("GET /page"), 1)

    def test_json_is_rejected_from_the_browser_response(self):
        result = self._fetch("/data")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.CONTENT_TYPE_REJECTED.value)

    def test_a_page_with_no_length_header_is_still_measured(self):
        from piedomains.config import configure, get_config

        self.addCleanup(configure, max_page_bytes=get_config().max_page_bytes)
        configure(max_page_bytes=100_000)
        result = self._fetch("/big")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.CONTENT_TOO_LARGE.value)

    def test_a_page_that_fakes_its_size_is_still_measured(self):
        from piedomains.config import configure, get_config

        self.addCleanup(configure, max_page_bytes=get_config().max_page_bytes)
        configure(max_page_bytes=100_000)
        result = self._fetch("/liar")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.CONTENT_TOO_LARGE.value)
        self.assertEqual(result.html, "")

    def test_a_server_error_page_is_not_content(self):
        result = self._fetch("/broken")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.HTTP_ERROR.value)
        self.assertEqual(result.html, "")

    def test_a_503_is_a_refusal_not_content(self):
        result = self._fetch("/maintenance")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.BOT_BLOCKED.value)

    def test_a_forced_download_is_refused_and_named(self):
        result = self._fetch("/file")
        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.CONTENT_TYPE_REJECTED.value)


if __name__ == "__main__":
    unittest.main()
