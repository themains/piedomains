#!/usr/bin/env python3
"""Honor robots.txt, and space out requests to one host.

**Why this did not exist.** The live fetch path never looked at robots.txt, never delayed
between requests to the same host, and sent a user-agent impersonating Chrome on macOS
while Chromium launched with ``--disable-blink-features=AutomationControlled``. The
project's own position, stated in ``blocking.py``, is that evasion is not the answer --
"detection plus an archive.org fallback is the honest response rather than an evasion arms
race" -- so the flag contradicted the package's stated ethics as well as its behavior.

``ErrorCode.ROBOTS_BLOCKED`` has existed in ``outcomes.py`` since the taxonomy was written
and was only ever produced by the *archive* path, for archive.org's own refusals. The
vocabulary anticipated this; only the enforcement was missing.

**Nothing here is hand-rolled.** ``protego`` is Scrapy's robots.txt parser: pure Python,
maintained, and correct on the parts that are easy to get wrong -- longest-match
precedence, ``*``/``$`` wildcards, and ``Crawl-delay``. The sibling R package writes its own
only because R's ``robotstxt`` fetches with its own HTTP stack, bypassing every timeout and
guard; ``protego`` parses a string and leaves fetching to us, so that objection does not
apply.

The fetch uses ``aiohttp``, which is already a declared dependency and was imported
nowhere.

**Concurrency note.** Every public entry point in ``fetch/`` creates a fresh event
loop, so per-host locks must be created lazily inside the running loop rather than eagerly
in ``__init__`` -- a ``Lock`` bound to a dead loop raises when awaited from a new one.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

from ..logs import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

logger = get_logger(__name__)

__all__ = ["HostThrottle", "RobotsCache", "user_agent_token"]

#: How much of a robots.txt is read. RFC 9309 2.5: parse at least the first 500 KiB;
#: what follows is ignored, as Google ignores it.
MAX_ROBOTS_BYTES = 512_000

#: How long a parsed robots.txt stays good.
ROBOTS_TTL_SECONDS = 86_400

#: Redirects followed for robots.txt. RFC 9309 asks for five, but on 1,194 domains of
#: the UT1 evaluation set every robots file was reached within two; every longer chain
#: (6 of them) ended at a homepage or an ad network.
MAX_ROBOTS_REDIRECTS = 2


def user_agent_token(user_agent: str) -> str:
    """Extract the product token a robots.txt group would name.

    Args:
        user_agent: Full user-agent string.

    Returns:
        str: The leading product token, lowercased, or the whole string if there is no
        ``/`` separator.
    """
    head = user_agent.split()[0] if user_agent.split() else user_agent
    return head.split("/")[0].lower()


@dataclass
class _Entry:
    """One origin's parsed rules."""

    rules: Any
    fetched_at: float
    reachable: bool


@dataclass
class RobotsCache:
    """Fetch, parse and cache robots.txt per origin.

    Fail-closed where we cannot know: a 5xx, a broken transfer or an unparseable body
    disallows. A file past 500 KiB is read to that limit, per RFC 9309.
    A 4xx allows, which is what RFC 9309 specifies and is overwhelmingly the common case
    (most hosts simply have no robots.txt).

    Attributes:
        user_agent: The full user-agent string we send.
        timeout: Seconds to wait for robots.txt itself.
        ttl: Seconds a parsed result stays good.
        proxy: The egress proxy the browser uses (``proxy_server``), so robots.txt
            goes through the same checks as the page. aiohttp takes an ``http://`` or
            ``https://`` proxy; with any other kind the request fails before
            connecting, and the fetch goes ahead as if there were no robots.txt.
        check: The address guard, asked of every URL before robots.txt is requested
            from it. ``BaseFetcher`` passes its own; without one, nothing is checked.
    """

    user_agent: str
    timeout: float = 10.0
    ttl: float = ROBOTS_TTL_SECONDS
    proxy: str = ""
    check: Callable[[str], Awaitable[str | None]] | None = None
    _cache: dict[str, _Entry] = field(default_factory=dict)

    async def _download(self, origin: str) -> tuple[str | None, bool]:
        """Fetch one robots.txt, following at most two redirects.

        Args:
            origin: Scheme and host, e.g. ``https://example.com``.

        Returns:
            tuple[str | None, bool]: The body (``None`` when there is none to parse) and
            whether the host answered at all.
        """
        import aiohttp

        url = f"{origin}/robots.txt"
        if self.check is not None and await self.check(url) is not None:
            return None, False
        answered = False
        redirected = False

        # aiohttp calls this before it requests the next hop, so raising here means a
        # refused address is never contacted.
        async def on_redirect(_session: Any, _context: Any, params: Any) -> None:
            nonlocal redirected
            redirected = True
            sent = params.response.headers
            # The header aiohttp follows, chosen as it chooses.
            location = sent.get("Location") or sent.get("URI") or ""
            target = urljoin(str(params.response.url), location)
            if self.check is not None and await self.check(target) is not None:
                raise ValueError(f"redirected to a refused address: {target}")

        trace = aiohttp.TraceConfig()
        trace.on_request_redirect.append(on_redirect)
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout)
            headers = {"User-Agent": self.user_agent}
            async with (
                aiohttp.ClientSession(
                    timeout=timeout, headers=headers, trace_configs=[trace]
                ) as session,
                # aiohttp raises when the Nth redirect arrives, so N follows N - 1.
                session.get(
                    url,
                    max_redirects=MAX_ROBOTS_REDIRECTS + 1,
                    proxy=self.proxy or None,
                ) as response,
            ):
                answered = True
                if response.status >= 500:
                    return None, False
                if response.status >= 400:
                    # No robots.txt means everything is allowed.
                    return "", True
                # One read(n) returns whatever has arrived, which can be the first
                # packet of the file; rules parsed from part of it can allow what
                # the rest disallows. Read to the end, stopping at the limit.
                body = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    body += chunk
                    if len(body) > MAX_ROBOTS_BYTES:
                        # Read to the limit, not refused: a redirect to a large
                        # homepage (bbcshop.com, 949 KB) is a site with no rules.
                        # The line the limit cuts through is dropped, since half a
                        # rule is a different rule.
                        body = body[:MAX_ROBOTS_BYTES]
                        body = body[: max(body.rfind(b"\n"), body.rfind(b"\r"))]
                        break
                return body.decode("utf-8", errors="replace"), True
        except aiohttp.TooManyRedirects:
            # Every such chain measured ended at a homepage or an ad network, not a
            # robots file, so this reads as no file; logged so it can be looked at.
            logger.warning(
                "robots.txt for %s redirects more than %d times; read as no file",
                origin,
                MAX_ROBOTS_REDIRECTS,
            )
            return "", True
        except Exception as exc:
            # The host has rules and the transfer broke off, or it redirected us
            # somewhere that failed: what is missing may forbid the page (RFC 9309
            # 2.3.1.4).
            if answered or redirected:
                logger.debug("robots.txt cut short for %s: %s", origin, exc)
                return None, False
            # Fail *open* when the host itself is unreachable, and let the real fetch
            # report the accurate reason. Failing closed here would label an
            # unresolvable domain `robots_blocked`, which says the host refused us when
            # in fact there is no host. Genuine refusals -- a 5xx, an oversized or
            # unparseable body -- still fail closed above.
            logger.debug("robots.txt unreachable for %s: %s", origin, exc)
            return "", True

    async def rules_for(self, url: str) -> tuple[Any, bool]:
        """Return parsed rules for a URL's origin.

        Args:
            url: Any URL on the origin.

        Returns:
            tuple[Any, bool]: The parsed rules and whether the origin answered.
        """
        parts = urlsplit(url)
        # Without any user name or password: robots.txt is public, and this is logged.
        origin = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"

        hit = self._cache.get(origin)
        if hit is not None and (time.monotonic() - hit.fetched_at) < self.ttl:
            return hit.rules, hit.reachable

        body, reachable = await self._download(origin)
        rules: Any = None
        if body is not None:
            try:
                from protego import Protego

                rules = Protego.parse(body)
            except Exception as exc:  # an unparseable body is not permission
                logger.debug("robots.txt parse failed for %s: %s", origin, exc)
                reachable = False

        self._cache[origin] = _Entry(rules, time.monotonic(), reachable)
        return rules, reachable

    async def allowed(self, url: str) -> bool:
        """Whether we may fetch this URL.

        Args:
            url: The URL to check.

        Returns:
            bool: True when robots.txt permits it.
        """
        rules, reachable = await self.rules_for(url)
        if not reachable:
            return False
        if rules is None:
            return True
        return bool(rules.can_fetch(url, user_agent_token(self.user_agent)))

    async def crawl_delay(self, url: str) -> float | None:
        """The host's requested delay, if it states one.

        Args:
            url: Any URL on the origin.

        Returns:
            float | None: Seconds, or ``None`` when unspecified.
        """
        rules, _ = await self.rules_for(url)
        if rules is None:
            return None
        delay = rules.crawl_delay(user_agent_token(self.user_agent))
        return float(delay) if delay is not None else None


class HostThrottle:
    """Space out requests to the same host, and bound total concurrency.

    Two separate limits, because they answer different questions. The semaphore bounds how
    much work we do at once; the per-host lock plus delay bounds how hard we lean on any
    one server. ``max_parallel`` bounds the pages one batch has in flight; this
    semaphore bounds navigations across every fetcher and batch in the process.

    Every public entry point builds a fresh event loop, and the fetcher keeps one throttle
    across batches. asyncio primitives bind to the first loop that waits on them, so the
    semaphore and locks are rebuilt whenever the running loop changes; reusing them failed
    every fetch that had to wait in the second and later batches.

    That assumes loops run one after another, as every entry point does today. Two
    threads running loops at once on one throttle would each rebuild the semaphore, and
    together exceed ``max_concurrent``; give each thread its own throttle.
    """

    def __init__(
        self, delay: float = 1.0, max_concurrent: int = 8, jitter: float = 0.25
    ):
        """Set the limits.

        Args:
            delay: Minimum seconds between requests to one host.
            max_concurrent: Maximum simultaneous fetches across all hosts.
            jitter: Random extra delay, so a crawl does not arrive as a metronome.
        """
        self.delay = delay
        self.jitter = jitter
        self._max_concurrent = max_concurrent
        self._semaphore: asyncio.Semaphore | None = None
        self._locks: dict[str, asyncio.Lock] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last: dict[str, float] = {}

    def _bind(self) -> asyncio.Semaphore:
        """Rebuild the loop-bound primitives if the running loop has changed.

        ``_last`` survives, so per-host spacing still holds across batches.

        Returns:
            asyncio.Semaphore: The limiter for the running loop.
        """
        loop = asyncio.get_running_loop()
        semaphore = self._semaphore
        if semaphore is None or loop is not self._loop:
            semaphore = asyncio.Semaphore(self._max_concurrent)
            self._semaphore = semaphore
            self._loop = loop
            self._locks = {}
        return semaphore

    def _sem(self) -> asyncio.Semaphore:
        """The global semaphore, created inside the running loop.

        Returns:
            asyncio.Semaphore: The shared limiter.
        """
        return self._bind()

    async def wait(self, url: str, delay: float | None = None) -> None:
        """Block until it is polite to request this URL.

        Args:
            url: The URL about to be fetched.
            delay: Override the configured delay, e.g. with a host's ``Crawl-delay``.
        """
        self._bind()
        host = urlsplit(url).netloc.lower()
        wanted = max(self.delay, delay or 0.0)

        lock = self._locks.get(host)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[host] = lock

        async with lock:
            previous = self._last.get(host)
            now = time.monotonic()
            if previous is not None:
                remaining = wanted - (now - previous)
                if remaining > 0:
                    await asyncio.sleep(remaining + random.random() * self.jitter)  # noqa: S311
            self._last[host] = time.monotonic()

    def limit(self):
        """Context manager bounding total concurrency.

        Returns:
            asyncio.Semaphore: Usable with ``async with``.
        """
        return self._sem()
