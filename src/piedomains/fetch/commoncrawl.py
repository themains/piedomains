"""Fetch a domain's homepage from Common Crawl: the last fallback after archive.org.

Common Crawl is good at bulk -- the crawl already happened, so reading it meets no bot
wall -- and bad at being there: a crawl is a sample of the web, not a census. On the
evaluation set the newest crawl held 531 of 1,558 homepages, and the text model was as
accurate on them as on live pages (0.770 vs 0.777 on the 443 both labeled).

The lookup and the download go through ``cdx-toolkit``, the client Common Crawl
maintains and names as an example of good practice. It queries each crawl's index,
reads the WARC record by byte range, and does the pacing Common Crawl asks for
(https://commoncrawl.org/faq, https://status.commoncrawl.org/):

- **Sleep between calls, one at a time.** cdx-toolkit spaces requests to each host
  (1 s to the index, 0.55 s to the data), and the fallback asks for one domain at a
  time, never in parallel.
- **A 503 means slow down.** cdx-toolkit waits and retries with doubling sleeps,
  without a limit. A classification run cannot wait without a limit, so a lookup
  that outlasts ``commoncrawl_timeout`` is abandoned and Common Crawl is not asked
  again for an hour in this process.
- **A blocked address waits 24 hours.** Common Crawl's rate limiting answers 403. On
  one, the pause is written to disk, so a new process does not try again for 24 hours.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..logs import get_logger
from ..outcomes import ErrorCode
from ..urls import host_of, is_fetchable, page_url
from .base import BaseFetcher, FetchResult, read_capture

logger = get_logger(__name__)

__all__ = ["CommonCrawlFetcher", "fetch_page"]

#: After a lookup outlasts the deadline: Common Crawl is overloaded, so stop asking.
TIMEOUT_PAUSE = 3600.0
#: After a 403: the FAQ's "wait 24 hours before trying again".
BLOCK_PAUSE = 24 * 3600.0
#: Survives the process, so a rerun honors a block too.
PAUSE_FILE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "piedomains"
    / "commoncrawl-paused-until"
)

_paused_until = 0.0
_fetchers: dict[int, Any] = {}


class RefusedError(RuntimeError):
    """Common Crawl refused us (403): its rate limiting, not a missing page."""


def paused_until() -> float:
    """When Common Crawl may next be asked, as a Unix time.

    Returns:
        float: The later of this process's pause and the one on disk.
    """
    try:
        on_disk = float(PAUSE_FILE.read_text())
    except (OSError, ValueError):
        on_disk = 0.0
    return max(_paused_until, on_disk)


def pause(seconds: float, *, persist: bool = False) -> None:
    """Stop asking Common Crawl for a while.

    Args:
        seconds: How long.
        persist: Also record it on disk, for other processes.
    """
    global _paused_until
    _paused_until = max(_paused_until, time.time() + seconds)
    if persist:
        try:
            PAUSE_FILE.parent.mkdir(parents=True, exist_ok=True)
            PAUSE_FILE.write_text(str(_paused_until))
        except OSError as exc:
            logger.warning(f"Could not record the Common Crawl pause: {exc}")


def _fetcher(crawls: int) -> Any:
    """One ``CDXFetcher`` per crawl count; it reads the crawl list once, on creation.

    Args:
        crawls: How many of the newest crawls to search.

    Returns:
        cdx_toolkit.CDXFetcher: The fetcher.
    """
    if crawls not in _fetchers:
        import cdx_toolkit

        _fetchers[crawls] = cdx_toolkit.CDXFetcher(source="cc", crawl=str(crawls))
    return _fetchers[crawls]


def _index_key(url: str) -> str | None:
    """What to ask the index for: the requested page itself, without its scheme.

    Args:
        url: URL or bare domain.

    Returns:
        str | None: ``host/path?query``, or None for an input naming no host or one on
        a port other than the scheme's own, which the index cannot be asked about.
    """
    host = host_of(url)
    if not host:
        return None
    parts = urlsplit(page_url(url))
    try:
        port = parts.port
    except ValueError:
        return None
    if port is not None and port != {"http": 80, "https": 443}.get(parts.scheme):
        return None
    return f"{host}{parts.path or '/'}" + (f"?{parts.query}" if parts.query else "")


def fetch_page(url: str, *, crawls: int = 3) -> tuple[str, str, str] | None:
    """A status-200 HTML capture of a page from the newest crawl with one.

    Blocking, and as slow as Common Crawl makes it; see the module docstring.

    Args:
        url: URL or bare domain; a bare domain means its homepage.
        crawls: How many of the newest crawls to search.

    Returns:
        tuple[str, str, str] | None: HTML, capture timestamp and captured URL, or
        None when no crawl holds one.

    Raises:
        RefusedError: Common Crawl answered 403.
        requests.HTTPError: Any other error status.
    """
    import requests

    key = _index_key(url)
    if key is None:
        return None
    try:
        # The index matches the page exactly, with or without `www.` and whatever the
        # scheme. Crawls are asked newest first, and a limit of one stops at the first
        # crawl that has the page: each index query takes seconds, and older crawls
        # are asked only when the newer ones have nothing.
        captures = _fetcher(crawls).get(
            key, filter=["status:200", "mime-detected:text/html"], limit=1
        )
        if not captures:
            return None
        best = max(captures, key=lambda c: c["timestamp"])
        html = best.content.decode("utf-8", errors="replace")
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 403:
            raise RefusedError(str(exc)) from exc
        raise
    return html, str(best["timestamp"]), str(best["url"])


async def _with_deadline(work: Callable[[], Any], seconds: float) -> Any:
    """Run blocking work in a thread, giving up on it after ``seconds``.

    A daemon thread rather than ``asyncio.to_thread``: the default executor is joined
    when the event loop closes, so an abandoned lookup would hold up the caller's run
    anyway. The abandoned thread keeps cdx-toolkit's pacing until it ends.

    Args:
        work: The blocking call.
        seconds: The deadline.

    Returns:
        Any: What ``work`` returned. ``TimeoutError`` when the deadline passes.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()

    def settle(value: Any, error: BaseException | None) -> None:
        if future.done():
            return
        if error is None:
            future.set_result(value)
        else:
            future.set_exception(error)

    def run() -> None:
        try:
            outcome: tuple[Any, BaseException | None] = (work(), None)
        except Exception as exc:
            outcome = (None, exc)
        # The loop may have closed after the deadline passed.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(settle, *outcome)

    threading.Thread(target=run, daemon=True, name="commoncrawl").start()
    return await asyncio.wait_for(future, seconds)


class CommonCrawlFetcher(BaseFetcher):
    """Fetch a page's newest Common Crawl capture, text only."""

    async def fetch_single(
        self, url: str, screenshot_path: str | None = None
    ) -> FetchResult:
        """Fetch one page's capture.

        Args:
            url: URL or bare domain; a bare domain means its homepage.
            screenshot_path: Ignored: Common Crawl stores pages, not renderings.

        Returns:
            FetchResult: The outcome, with ``source="commoncrawl"`` and the capture's
            ``snapshot_timestamp``.
        """
        url = page_url(url)
        result = FetchResult(url=url, success=False, source="commoncrawl")
        if not is_fetchable(url):
            result.error = "not an http or https URL on a valid host"
            result.error_code = ErrorCode.INVALID_DOMAIN.value
            return result
        # cdx-toolkit makes its own requests and cannot be pointed at a proxy, so a
        # run confined to one does not reach Common Crawl at all.
        if self.config.proxy_server.strip():
            result.error = "Common Crawl is not used when proxy_server is set"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        until = paused_until()
        if time.time() < until:
            result.error = f"Common Crawl paused until {time.ctime(until)}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result

        config = self.config
        try:
            found = await _with_deadline(
                lambda: fetch_page(url, crawls=config.commoncrawl_crawls),
                config.commoncrawl_timeout,
            )
        except TimeoutError:
            pause(TIMEOUT_PAUSE)
            logger.warning(
                f"Common Crawl took over {config.commoncrawl_timeout:.0f}s; "
                f"not asking it again for an hour"
            )
            result.error = "Common Crawl lookup timed out"
            result.error_code = ErrorCode.TIMEOUT.value
            return result
        except RefusedError as exc:
            pause(BLOCK_PAUSE, persist=True)
            logger.warning(
                f"Common Crawl refused us ({exc}); not asking it again for 24 hours, "
                f"as its FAQ asks. Delete {PAUSE_FILE} to override."
            )
            result.error = "Common Crawl refused the request (403)"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        except Exception as exc:
            result.error = f"Common Crawl error: {exc}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result

        if found is None:
            result.error = "no Common Crawl capture of the homepage"
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result
        html, result.snapshot_timestamp, captured = found
        if not read_capture(result, html, "Common Crawl capture"):
            return result
        result.success = True
        logger.info(
            f"Common Crawl {captured} from {result.snapshot_timestamp} "
            f"({len(html)} bytes, {len(result.text)} chars of text)"
        )
        return result

    async def fetch_batch(
        self, urls: list[str], screenshot_paths: list[str]
    ) -> list[FetchResult]:
        """Fetch several domains, one after another.

        Args:
            urls: URLs or bare domains.
            screenshot_paths: Ignored; aligned with ``urls``.

        Returns:
            list[FetchResult]: One result per URL, in input order.
        """
        return [await self.fetch_single(u) for u in urls]
