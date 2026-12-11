"""``max_parallel`` is the number of pages a batch has in flight.

A batch used to open one page per URL and gather them all, so ``max_parallel=1``
still had every page loading at once; only browser contexts were bounded. A
server that counts concurrent requests is the only thing that can tell.
"""

import asyncio
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

from .conftest import skip_if_no_browser

_PAGE = (
    b"<html><head><title>t</title></head><body>"
    + b"<p>word </p>" * 60
    + b"</body></html>"
)


class _Counting(BaseHTTPRequestHandler):
    lock = threading.Lock()
    in_flight = 0
    peak: ClassVar[list[int]] = [0]

    def do_GET(self):
        if not self.path.startswith("/p"):
            self.send_response(404)
            self.end_headers()
            return
        cls = type(self)
        with cls.lock:
            cls.in_flight += 1
            cls.peak[0] = max(cls.peak[0], cls.in_flight)
        try:
            time.sleep(0.4)
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(_PAGE)))
            self.end_headers()
            self.wfile.write(_PAGE)
        finally:
            with cls.lock:
                cls.in_flight -= 1

    def log_message(self, format, *args):
        pass


@skip_if_no_browser()
class TestPagesInFlight(unittest.TestCase):
    def setUp(self):
        from piedomains.config import configure, get_config

        keys = ("check_addresses", "archive_fallback", "crawl_delay")
        self.addCleanup(configure, **{k: getattr(get_config(), k) for k in keys})
        configure(check_addresses=False, archive_fallback=False, crawl_delay=0)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Counting)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def _peak(self, max_parallel):
        from piedomains.fetch import PlaywrightFetcher

        _Counting.peak[0] = 0
        urls = [f"{self.base}/p{i}" for i in range(4)]
        shots = [str(Path(tempfile.mkdtemp()) / f"{i}.png") for i in range(4)]
        results = asyncio.run(
            PlaywrightFetcher(max_parallel=max_parallel).fetch_batch(urls, shots)
        )
        self.assertTrue(all(r.success for r in results), [r.error for r in results])
        return _Counting.peak[0]

    def test_one_means_one_page_at_a_time(self):
        self.assertEqual(self._peak(1), 1)

    def test_two_means_at_most_two(self):
        self.assertEqual(self._peak(2), 2)


if __name__ == "__main__":
    unittest.main()
