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
  (1 s to the index, 0.55 s to the data), and a process-wide lock lets one lookup run
  at a time, whichever fetcher or event loop asks.
- **Temporary failures.** cdx-toolkit owns HTTP retries and exponential backoff.
  One asyncio deadline covers queueing, pacing and the child process. After
  repeated failures, skip the archive for the rest of this collection.
- **Access denied.** A 403 does not establish an IP block. As a precaution we
  observe the FAQ's 24-hour wait for a possible block, including across restarts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import time
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..logs import get_logger
from ..outcomes import ErrorCode
from ..urls import host_of, is_fetchable, page_url
from .base import BaseFetcher, FetchResult, read_capture

logger = get_logger(__name__)

__all__ = ["CommonCrawlFetcher", "fetch_page"]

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
#: One lookup at a time across every fetcher and event loop in the process.
_one_at_a_time = threading.Lock()
#: cdx-toolkit spaces requests within a process, and each lookup is a new process, so
#: the spacing between lookups is kept here: at least its 1 s index interval.
LOOKUP_GAP = 1.0
_last_lookup_ended = 0.0


class RefusedError(RuntimeError):
    """Common Crawl refused us (403): the reason is unknown."""


class TooLargeError(RuntimeError):
    """The capture is over ``max_page_bytes``; the child did not send it."""

    def __init__(self, detail: str, timestamp: str = ""):
        """Record why, and which capture.

        Args:
            detail: The message.
            timestamp: The capture's ``YYYYMMDDHHMMSS``.
        """
        super().__init__(detail)
        self.timestamp = timestamp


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
            # Written whole and renamed, so a reader never sees half a number.
            partial = PAUSE_FILE.with_name(f"{PAUSE_FILE.name}.{os.getpid()}")
            partial.write_text(str(max(_paused_until, paused_until())))
            partial.replace(PAUSE_FILE)
        except OSError as exc:
            logger.warning(f"Could not record the Common Crawl pause: {exc}")


def _fetcher(crawls: int) -> Any:
    """One ``CDXFetcher`` per crawl count. The crawl list is cached on disk by it.

    Args:
        crawls: How many of the newest crawls to search.

    Returns:
        cdx_toolkit.CDXFetcher: The fetcher.
    """
    if crawls not in _fetchers:
        import cdx_toolkit

        # A one-element list: cdx-toolkit reads a bare "10" as the crawl names "1"
        # and "0".
        _fetchers[crawls] = cdx_toolkit.CDXFetcher(source="cc", crawl=[str(crawls)])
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
        if (
            exc.response is not None
            and exc.response.status_code == HTTPStatus.FORBIDDEN
        ):
            raise RefusedError(str(exc)) from exc
        raise
    return html, str(best["timestamp"]), str(best["url"])


def _worker_argv(url: str, crawls: int, seconds: float, limit: int) -> list[str]:
    """The command that looks one page up in a separate process.

    Args:
        url: The page.
        crawls: How many of the newest crawls to search.
        seconds: The child's own lifetime limit.
        limit: The largest page, in UTF-8 bytes, the child may send back.

    Returns:
        list[str]: The argv.
    """
    entry = "import sys; from piedomains.fetch.commoncrawl import _main; _main(sys.argv[1:])"
    # -P keeps the working directory off the import path: with -c it would come first,
    # so a json.py wherever the caller runs would be imported in its place.
    return [
        sys.executable,
        "-P",
        "-c",
        entry,
        url,
        str(crawls),
        str(seconds),
        str(limit),
        # The parent's id from the parent: a child that asked for it could start
        # after the parent died and read its adoptive parent instead.
        str(os.getpid()),
    ]


async def _lookup(
    url: str, crawls: int, seconds: float, limit: int
) -> tuple[str, str, str] | None:
    """Run :func:`fetch_page` in a child process, killed at ``seconds``.

    Args:
        url: The page.
        crawls: How many of the newest crawls to search.
        seconds: The deadline.
        limit: The largest page, in UTF-8 bytes, to accept.

    Returns:
        tuple[str, str, str] | None: What :func:`fetch_page` returned.
        ``TimeoutError`` passes through past the deadline.

    Raises:
        RefusedError: Common Crawl answered 403.
        TooLargeError: The capture is over ``limit``.
        RuntimeError: The lookup failed otherwise, or the child gave no answer.
    """
    # stdin is held open and never written: the child ends when it closes, which the
    # operating system does when this process dies, on every platform.
    deadline = asyncio.get_running_loop().time() + seconds
    proc = await asyncio.create_subprocess_exec(
        *_worker_argv(url, crawls, seconds, limit),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    if proc.stdout is None or proc.stdin is None:
        proc.kill()
        raise RuntimeError("lookup process started without its pipes")
    try:
        # Not communicate(): it closes stdin at once, which would end the child.
        out = await asyncio.wait_for(
            proc.stdout.read(), deadline - asyncio.get_running_loop().time()
        )
    finally:
        proc.stdin.close()
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        # Drained to the end first: unread output in the pipe keeps wait() from
        # returning (see asyncio's Process.wait), which would hold the lookup lock.
        await proc.stdout.read()
        await proc.wait()
    try:
        answer = json.loads(out.decode("utf-8"))
    except ValueError:
        raise RuntimeError(f"lookup process exited with {proc.returncode}") from None
    if answer["kind"] == "refused":
        raise RefusedError(answer["detail"])
    if answer["kind"] == "too_large":
        raise TooLargeError(answer["detail"], answer.get("timestamp") or "")
    if answer["kind"] == "error":
        raise RuntimeError(answer["detail"])
    found = answer["found"]
    return None if found is None else (found[0], found[1], found[2])


def _exit_at_eof() -> None:
    """End this child when its stdin reaches end-of-file."""
    sys.stdin.buffer.read()
    os._exit(3)


def _watch(seconds: float, parent: int) -> None:
    """End this child at its deadline, or as soon as its parent is gone.

    The parent kills the child at the deadline, but a parent that is itself killed
    cannot, and cdx-toolkit would go on retrying without a limit. Two signals, since
    neither covers every case: end-of-file on the stdin the parent holds open (the
    only one Windows gives, where ``os.getppid`` keeps reporting a dead parent), and
    on POSIX a change of parent id (which still works when a process the parent
    forked holds the pipe open).

    Args:
        seconds: The lifetime limit.
        parent: The parent's process id.
    """
    threading.Thread(target=_exit_at_eof, daemon=True).start()
    end = time.monotonic() + seconds
    posix = sys.platform != "win32"
    while time.monotonic() < end and not (posix and os.getppid() != parent):
        time.sleep(max(0.0, min(0.2, end - time.monotonic())))
    os._exit(3)


def _main(argv: list[str]) -> None:
    """Child-process entry point: look one page up, write the answer as UTF-8 JSON.

    Args:
        argv: ``[url, crawls, seconds, limit, parent pid]``.
    """
    url, crawls, seconds, limit = argv[0], int(argv[1]), float(argv[2]), int(argv[3])
    threading.Thread(target=_watch, args=(seconds, int(argv[4])), daemon=True).start()
    try:
        found = fetch_page(url, crawls=crawls)
        if found is not None and len(found[0].encode("utf-8", "replace")) > limit:
            answer: dict[str, Any] = {
                "kind": "too_large",
                "detail": f"Common Crawl capture is over the {limit:,}-byte limit",
                "timestamp": found[1],
            }
        else:
            answer = {"kind": "ok", "found": found}
    except RefusedError as exc:
        # Recorded here, the moment it is known: the parent may kill this process
        # before it reads the answer.
        pause(BLOCK_PAUSE, persist=True)
        answer = {"kind": "refused", "detail": str(exc)}
    except Exception as exc:
        answer = {"kind": "error", "detail": f"{type(exc).__name__}: {exc}"}
    # Bytes, not text: the inherited stdout encoding (PYTHONIOENCODING) must not
    # change what the parent reads.
    sys.stdout.buffer.write(json.dumps(answer).encode("utf-8"))
    sys.stdout.buffer.flush()


class CommonCrawlFetcher(BaseFetcher):
    """Fetch a page's newest Common Crawl capture, text only."""

    # A timed breaker would reopen halfway through a collection. This budget
    # belongs to one fetcher and is checked under the existing lookup lock.
    _failures: int = 0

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
            result.commoncrawl_status = "proxy_disabled"
            return result
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.commoncrawl_timeout
        try:
            async with asyncio.timeout_at(deadline) as budget:
                while not _one_at_a_time.acquire(blocking=False):
                    await asyncio.sleep(0.05)
                try:
                    return await self._fetch_locked(url, result, deadline, budget)
                finally:
                    _one_at_a_time.release()
        except TimeoutError:
            result.commoncrawl_status = "queue_timeout"
            result.error = "Common Crawl deadline expired before lookup"
            result.error_code = ErrorCode.TIMEOUT.value
            return result

    async def _fetch_locked(
        self, url: str, result: FetchResult, deadline: float, budget: asyncio.Timeout
    ) -> FetchResult:
        """Look up a page within the time left after queueing.

        Args:
            url: The page.
            result: The record to fill.
            deadline: Absolute deadline on the event loop clock.
            budget: Queue timeout handed off to the child process.

        Returns:
            FetchResult: The outcome.

        Raises:
            TimeoutError: Queueing or pacing consumed the entire budget.
        """
        global _last_lookup_ended
        config = self.config
        if self._failures >= config.commoncrawl_max_failures:
            result.commoncrawl_status = "skipped_after_failures"
            result.error = "Common Crawl skipped after repeated failures in this run"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        if time.time() >= paused_until():
            await asyncio.sleep(
                max(0.0, _last_lookup_ended + LOOKUP_GAP - time.monotonic())
            )
        until = paused_until()
        if time.time() < until:
            result.commoncrawl_status = "skipped_after_denial"
            result.error = (
                f"Common Crawl paused after HTTP 403 until {time.ctime(until)}"
            )
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError
        # The child reader owns the remaining timeout, including process startup.
        # A second cancellation could interrupt its pipe cleanup.
        budget.reschedule(None)
        try:
            found = await _lookup(
                url, config.commoncrawl_crawls, remaining, config.max_page_bytes
            )
        except TimeoutError:
            result.commoncrawl_status = "timeout"
            result.error = "Common Crawl lookup timed out"
            result.error_code = ErrorCode.TIMEOUT.value
            return result
        except TooLargeError as exc:
            result.commoncrawl_status = "unusable"
            result.snapshot_timestamp = exc.timestamp
            result.error = str(exc)
            result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
            return result
        except RefusedError:
            pause(BLOCK_PAUSE, persist=True)
            result.commoncrawl_status = "denied"
            result.error = (
                "Common Crawl denied access (HTTP 403). "
                f"Skipping Common Crawl until {time.ctime(paused_until())}."
            )
            logger.warning(result.error)
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        except Exception as exc:
            result.commoncrawl_status = "error"
            result.error = f"Common Crawl error: {exc}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        finally:
            _last_lookup_ended = time.monotonic()
            if result.commoncrawl_status in {"timeout", "error"}:
                self._failures += 1
                if self._failures == config.commoncrawl_max_failures:
                    logger.warning(
                        f"Skipping Common Crawl for the rest of this run after {self._failures} consecutive failures"
                    )
            elif result.commoncrawl_status == "unusable":
                self._failures = 0

        self._failures = 0
        if found is None:
            result.commoncrawl_status = "no_capture"
            result.error = "no Common Crawl capture of the page"
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result
        html, result.snapshot_timestamp, captured = found
        result.commoncrawl_status = "unusable"
        if not read_capture(result, html, "Common Crawl capture"):
            return result
        result.commoncrawl_status = "recovered"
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
