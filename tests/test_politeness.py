#!/usr/bin/env python

"""Tests for robots.txt compliance and per-host throttling.

The live fetch path had none of this: robots.txt was never fetched, there was no delay
between requests to one host, and the user-agent impersonated Chrome while Chromium
launched with an automation-hiding flag. ``ErrorCode.ROBOTS_BLOCKED`` existed in the
taxonomy from the start and was only ever produced by the archive path.

Every test but the last patches ``aiohttp`` and reaches no network at all. The last one
runs a stdlib server on loopback, because the property it checks -- that a disallowed URL
is never requested -- can only be shown by a server that can report what it was asked for.
"""

import asyncio
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar
from unittest.mock import patch

from piedomains.fetch.politeness import HostThrottle, RobotsCache, user_agent_token

AGENT = "piedomains/0.13 (+https://github.com/themains/piedomains)"


def run(coro):
    """Run a coroutine to completion."""
    return asyncio.run(coro)


def cache_with(body, reachable=True):
    """A RobotsCache whose download step returns a fixed body."""
    cache = RobotsCache(user_agent=AGENT)

    async def fake(origin):
        return body, reachable

    cache._download = fake  # type: ignore[method-assign]
    return cache


class TestUserAgentToken(unittest.TestCase):
    """robots.txt groups name a product token, not a whole UA string."""

    def test_extracts_the_product_token(self):
        self.assertEqual(user_agent_token(AGENT), "piedomains")
        self.assertEqual(user_agent_token("rdomains/0.5.0 (+url)"), "rdomains")
        self.assertEqual(user_agent_token("bare"), "bare")


class TestRobotsRules(unittest.TestCase):
    """Parsing is protego's job; these pin the behavior we depend on."""

    def test_disallow_is_honoured(self):
        cache = cache_with("User-agent: *\nDisallow: /private\n")
        self.assertFalse(run(cache.allowed("https://x.com/private/page")))
        self.assertTrue(run(cache.allowed("https://x.com/public")))

    def test_longest_match_wins(self):
        cache = cache_with("User-agent: *\nDisallow: /a\nAllow: /a/ok\n")
        self.assertFalse(run(cache.allowed("https://x.com/a/no")))
        self.assertTrue(run(cache.allowed("https://x.com/a/ok")))

    def test_a_group_naming_us_beats_the_wildcard(self):
        cache = cache_with(
            "User-agent: *\nDisallow:\n\nUser-agent: piedomains\nDisallow: /\n"
        )
        self.assertFalse(run(cache.allowed("https://x.com/anything")))

    def test_crawl_delay_is_read(self):
        cache = cache_with("User-agent: *\nCrawl-delay: 5\n")
        self.assertEqual(run(cache.crawl_delay("https://x.com/")), 5.0)

    def test_no_robots_file_allows_everything(self):
        cache = cache_with("")
        self.assertTrue(run(cache.allowed("https://x.com/anything")))

    def test_results_are_cached_per_origin(self):
        cache = RobotsCache(user_agent=AGENT)
        calls = []

        async def fake(origin):
            calls.append(origin)
            return "User-agent: *\nDisallow: /no\n", True

        cache._download = fake  # type: ignore[method-assign]
        run(cache.allowed("https://x.com/a"))
        run(cache.allowed("https://x.com/b"))
        run(cache.allowed("https://other.com/a"))
        self.assertEqual(calls, ["https://x.com", "https://other.com"])


class TestFailureDirection(unittest.TestCase):
    """Which way to fail is the whole design, and it differs by cause."""

    def test_a_server_error_fails_closed(self):
        # The host is there and broken. We do not know what it permits, so we do not go.
        cache = cache_with(None, reachable=False)
        self.assertFalse(run(cache.allowed("https://x.com/")))

    def test_an_unreachable_host_fails_open(self):
        # There is no host. Failing closed here would report `robots_blocked` -- that the
        # host refused us -- when the truth is a DNS failure the fetch will report
        # accurately. Two integration tests caught exactly this.
        cache = RobotsCache(user_agent=AGENT)

        async def boom(origin):
            raise OSError("Name or service not known")

        cache._download = boom  # type: ignore[method-assign]
        # _download's own handler converts the exception; call the real one.
        real = RobotsCache(user_agent=AGENT)
        with patch("aiohttp.ClientSession", side_effect=OSError("no such host")):
            self.assertTrue(run(real.allowed("https://no-such-host.invalid/")))

    def test_an_unparseable_body_is_not_permission(self):
        cache = RobotsCache(user_agent=AGENT)

        async def fake(origin):
            return "User-agent: *\nDisallow: /\n", True

        cache._download = fake  # type: ignore[method-assign]
        with patch("protego.Protego.parse", side_effect=ValueError("bad")):
            self.assertFalse(run(cache.allowed("https://x.com/")))


class TestHostThrottle(unittest.TestCase):
    """max_parallel bounds browser contexts, not navigations. This bounds navigations."""

    def test_requests_to_one_host_are_spaced(self):
        throttle = HostThrottle(delay=0.3, jitter=0.0)

        async def two():
            import time

            await throttle.wait("https://x.com/a")
            start = time.monotonic()
            await throttle.wait("https://x.com/b")
            return time.monotonic() - start

        self.assertGreaterEqual(run(two()), 0.3)

    def test_different_hosts_do_not_wait_on_each_other(self):
        throttle = HostThrottle(delay=0.5, jitter=0.0)

        async def two():
            import time

            await throttle.wait("https://a.com/")
            start = time.monotonic()
            await throttle.wait("https://b.com/")
            return time.monotonic() - start

        self.assertLess(run(two()), 0.3)

    def test_the_semaphore_binds_to_the_running_loop(self):
        # Every public entry point in fetch/ creates a fresh event loop, so state
        # built eagerly in __init__ would be bound to a dead one.
        throttle = HostThrottle(delay=0.0, jitter=0.0)

        async def once():
            async with throttle.limit():
                return True

        self.assertTrue(run(once()))
        self.assertTrue(asyncio.run(once()))

    def test_contended_fetches_survive_a_second_loop(self):
        # The fetcher keeps one throttle across batches and each batch gets a new loop.
        # The semaphore binds to the first loop that waits on it, so before the fix every
        # fetch that had to queue in batch two failed with "bound to a different event
        # loop" -- 200 of 1,590 domains in the UT1 evaluation.
        throttle = HostThrottle(delay=0.0, max_concurrent=2, jitter=0.0)

        async def one(i):
            async with throttle.limit():
                await throttle.wait(f"https://test.org/{i}")
                await asyncio.sleep(0.01)

        async def batch():
            return await asyncio.gather(
                *(one(i) for i in range(5)), return_exceptions=True
            )

        for _ in range(2):
            results = asyncio.run(batch())
            self.assertEqual([r for r in results if isinstance(r, Exception)], [])

    def test_same_host_waits_survive_a_second_loop(self):
        # With a delay, waits on one host queue on its lock, which binds to a loop just
        # as the semaphore does. Rebuilding only the semaphore still fails batch two.
        throttle = HostThrottle(delay=0.02, max_concurrent=8, jitter=0.0)

        async def batch():
            return await asyncio.gather(
                *(throttle.wait("https://test.org/") for _ in range(3)),
                return_exceptions=True,
            )

        for _ in range(2):
            results = asyncio.run(batch())
            self.assertEqual([r for r in results if isinstance(r, Exception)], [])


class _RobotsServer(BaseHTTPRequestHandler):
    """Serves a robots.txt that disallows everything, and records every path asked for."""

    hits: ClassVar[list] = []
    split: ClassVar[bool] = False

    def do_HEAD(self):
        self._respond(body=False)

    def do_GET(self):
        self._respond(body=True)

    def _respond(self, *, body):
        type(self).hits.append(f"{self.command} {self.path}")
        if self.path == "/robots.txt":
            payload = b"User-agent: *\nDisallow: /\n"
            content_type = "text/plain"
        else:
            payload = b"<html><body>" + b"page content " * 20 + b"</body></html>"
            content_type = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if not body:
            return
        if self.path == "/robots.txt" and type(self).split:
            # The disallow arrives in a second packet, after the first was read.
            cut = payload.index(b"Disallow")
            self.wfile.write(payload[:cut])
            self.wfile.flush()
            time.sleep(0.3)
            payload = payload[cut:]
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestRobotsDecidesBeforeAnythingIsRequested(unittest.TestCase):
    """A disallowed URL must never be requested.

    A content preflight once ran first, so a host whose robots file disallowed ``/`` was
    sent a HEAD before the fetcher reported ``robots_blocked``. Asking robots for
    permission after taking the thing it guards is not compliance, and only a server
    that records its requests can tell the difference.
    """

    def setUp(self):
        _RobotsServer.hits = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _RobotsServer)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_a_disallowed_url_is_never_requested(self):
        from piedomains.config import configure, get_config
        from piedomains.fetch import PlaywrightFetcher
        from piedomains.outcomes import ErrorCode

        original = get_config().check_addresses
        try:
            # The address guard would refuse a loopback literal long before robots got a
            # say, which would make this pass for the wrong reason.
            configure(check_addresses=False, obey_robots=True)
            result = run(
                PlaywrightFetcher().fetch_single(f"http://127.0.0.1:{self.port}/page")
            )
        finally:
            configure(check_addresses=original)

        self.assertFalse(result.success)
        self.assertEqual(result.error_code, ErrorCode.ROBOTS_BLOCKED.value)
        # The assertion that carries the fix: robots.txt was read, and nothing else was
        # touched. No browser launched either -- /page appears in no form.
        self.assertEqual(_RobotsServer.hits, ["GET /robots.txt"])

    def test_a_robots_file_in_two_packets_is_read_whole(self):
        _RobotsServer.split = True
        self.addCleanup(setattr, _RobotsServer, "split", False)
        self.test_a_disallowed_url_is_never_requested()


if __name__ == "__main__":
    unittest.main()


class _Proxy(BaseHTTPRequestHandler):
    """A forward proxy that records what it is asked for and answers itself."""

    asked: ClassVar[list[str]] = []

    def do_GET(self):
        type(self).asked.append(self.path)
        body = b"User-agent: *\nDisallow: /private\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class TestRobotsGoesThroughTheProxy(unittest.TestCase):
    """robots.txt is a request to the target host, so it takes the browser's proxy."""

    def test_robots_is_asked_of_the_proxy(self):
        _Proxy.asked = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Proxy)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        cache = RobotsCache(
            user_agent="piedomains-test",
            proxy=f"http://127.0.0.1:{server.server_address[1]}",
        )
        self.assertFalse(run(cache.allowed("http://site.example/private/x")))
        self.assertEqual(_Proxy.asked, ["http://site.example/robots.txt"])


async def _robots_hosts(routes):
    """Serve each of ``routes`` on a loopback port of its own.

    A route is called with every server's base URL and the requested path, and returns
    ``(status, headers, body)``, so one host can redirect robots.txt to the next.

    Returns:
        The servers, their base URLs, and every URL requested, in order.
    """
    asked, servers, bases = [], [], []

    def handler(route):
        async def serve(reader, writer):
            path = (await reader.readline()).split()[1].decode()
            while (await reader.readline()) not in (b"\r\n", b"\n", b""):
                pass
            answer = route(bases, path)
            asked.append(f"{bases[routes.index(route)]}{path}")
            if answer is None:  # the connection drops before any response
                writer.close()
                return
            status, headers, body = answer
            head = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
            writer.write(
                f"HTTP/1.1 {status} X\r\n{head}Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()

        return serve

    for route in routes:
        server = await asyncio.start_server(handler(route), "127.0.0.1", 0)
        servers.append(server)
        bases.append(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    return servers, bases, asked


def _moved_to(host, header="Location"):
    return lambda bases, path: (301, {header: f"{bases[host]}/robots.txt"}, b"")


def _rules(text):
    return lambda bases, path: (200, {}, text.encode())


class TestRobotsRedirects(unittest.TestCase):
    """robots.txt redirects are followed, at most two (see MAX_ROBOTS_REDIRECTS).

    facebook.fr, instagram.com and tajneflirtuje.com all redirect robots.txt to another
    host whose file disallows the homepage; reading the 3xx as "no file" ignored that.
    """

    def check(self, routes, path, refuse=()):
        """Ask whether ``path`` on the first host is allowed.

        Args:
            routes: One route per host.
            path: The page path on the first host.
            refuse: Indexes of hosts the address guard refuses.

        Returns:
            The verdict, the URLs requested, and the hosts' base URLs.
        """

        async def go():
            servers, bases, asked = await _robots_hosts(routes)

            async def guard(url):
                refused = any(url.startswith(bases[i]) for i in refuse)
                return "private_address" if refused else None

            try:
                cache = RobotsCache(
                    user_agent="piedomains-test", timeout=2, check=guard
                )
                return await cache.allowed(f"{bases[0]}{path}"), asked, bases
            finally:
                for server in servers:
                    server.close()

        return run(go())

    def test_rules_behind_a_redirect_are_obeyed(self):
        allowed, asked, bases = self.check(
            [_moved_to(1), _rules("User-agent: *\nDisallow: /\n")], "/"
        )
        self.assertFalse(allowed)
        self.assertEqual(asked, [f"{bases[0]}/robots.txt", f"{bases[1]}/robots.txt"])

    def test_a_relative_redirect_is_followed(self):
        def route(bases, path):
            if path == "/robots.txt":
                return 302, {"Location": "/real-robots.txt"}, b""
            return 200, {}, b"User-agent: *\nDisallow: /private\n"

        allowed, asked, bases = self.check([route], "/private/x")
        self.assertFalse(allowed)
        self.assertEqual(asked[-1], f"{bases[0]}/real-robots.txt")

    def test_two_redirects_are_followed(self):
        routes = [_moved_to(1), _moved_to(2), _rules("User-agent: *\nDisallow: /\n")]
        allowed, asked, _ = self.check(routes, "/")
        self.assertFalse(allowed)
        self.assertEqual(len(asked), 3)

    def test_a_third_redirect_means_no_file_and_is_logged(self):
        # On 1,194 eval domains every chain past two hops ended at a homepage.
        routes = [_moved_to(i + 1) for i in range(3)] + [
            _rules("User-agent: *\nDisallow: /\n")
        ]
        with self.assertLogs("piedomains", level="WARNING") as logs:
            allowed, asked, _ = self.check(routes, "/")
        self.assertTrue(allowed)
        self.assertEqual(len(asked), 3)
        self.assertIn("redirects more than 2 times", logs.output[0])

    def test_a_refused_hop_is_never_contacted(self):
        allow = _rules("User-agent: *\nAllow: /\n")
        for routes in (
            [_moved_to(1), allow],
            [_moved_to(1), _moved_to(2), allow],
            [_moved_to(1, "URI"), allow],  # which aiohttp follows too
        ):
            with self.subTest(hosts=len(routes)):
                allowed, asked, bases = self.check(routes, "/", refuse=(1,))
                self.assertFalse(allowed)
                self.assertEqual(asked, [f"{bases[0]}/robots.txt"])

    def test_the_first_host_is_guarded_too(self):
        # robots.txt is asked of wherever a page lands, which can be any address.
        allowed, asked, _ = self.check(
            [_rules("User-agent: *\nAllow: /\n")], "/", refuse=(0,)
        )
        self.assertFalse(allowed)
        self.assertEqual(asked, [])

    def test_a_robots_file_past_the_size_limit_is_read_to_the_limit(self):
        # RFC 9309 2.5: parse at least the first 500 KiB and ignore the rest, as Google
        # does. Refusing the whole file blocked bbcshop.com, whose robots.txt redirects
        # to a 949 KB homepage and has no rules at all.
        from piedomains.fetch.politeness import MAX_ROBOTS_BYTES

        rules = "User-agent: *\nDisallow: /private\n"
        filler = "# padding\n" * (MAX_ROBOTS_BYTES // 10 + 100)
        late = "User-agent: *\nDisallow: /late\n"
        route = _rules(rules + filler + late)
        self.assertFalse(self.check([route], "/private/x")[0])
        self.assertTrue(self.check([route], "/")[0])
        self.assertTrue(self.check([route], "/late")[0])

    def test_a_redirect_to_a_host_that_fails_is_not_permission(self):
        # RFC 9309 2.3.1.4: unreachable rules disallow. The site answered; only the
        # place it sent us failed, so this is not the "no such host" case.
        allowed, asked, bases = self.check(
            [_moved_to(1), lambda bases, path: None], "/"
        )
        self.assertFalse(allowed)
        self.assertIn(f"{bases[1]}/robots.txt", asked)

    def test_a_cut_keeps_whole_lines_whatever_their_ending(self):
        from piedomains.fetch.politeness import MAX_ROBOTS_BYTES

        for end in ("\n", "\r\n", "\r"):
            rules = f"User-agent: *{end}Disallow: /{end}"
            body = rules + f"# padding{end}" * (MAX_ROBOTS_BYTES // 10 + 100)
            with self.subTest(ending=repr(end)):
                self.assertFalse(self.check([_rules(body)], "/x")[0])
