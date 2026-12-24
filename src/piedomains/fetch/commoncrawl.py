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
- **A 503 means slow down.** cdx-toolkit waits and retries with doubling sleeps,
  without a limit. A classification run cannot wait without a limit, so each lookup
  runs in its own Python process, killed at ``commoncrawl_timeout``; the process also
  ends itself at that deadline or when its parent dies, so no request outlives the
  deadline, which a thread could not promise. That domain is given up on; after
  ``commoncrawl_max_timeouts`` lookups in a row time out, Common Crawl is not asked
  again in this process for ``commoncrawl_timeout_pause`` seconds.
- **A blocked address waits 24 hours** (``commoncrawl_block_pause``). The FAQ gives
  the 24 hours but not the status a block returns; we take Common Crawl's 403 as one.
  The refusal's time is written to disk, so a new process honors it too.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..logs import get_logger
from ..outcomes import ErrorCode
from ..urls import domain_of, host_of, is_fetchable, page_url
from .base import BaseFetcher, FetchResult, read_capture

logger = get_logger(__name__)

__all__ = ["CommonCrawlFetcher", "fetch_page"]

#: When Common Crawl last refused us. Survives the process, so a rerun honors a block
#: too. The time of the refusal is kept, not the end of the pause, so the pause's
#: length is whatever ``commoncrawl_block_pause`` says when it is checked.
REFUSED_FILE = (
    Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    / "piedomains"
    / "commoncrawl-refused-at"
)

#: Until when this process does not ask, after lookups in a row timed out.
_paused_until = 0.0
_refused_at = 0.0
#: Lookups in a row that timed out. An answer resets it; an unexplained error does not,
#: since it says nothing about whether the server is keeping up.
_timeouts_in_a_row = 0
_fetchers: dict[int, Any] = {}
#: One lookup at a time across every fetcher and event loop in the process.
_one_at_a_time = threading.Lock()
#: cdx-toolkit spaces requests within a process, and each lookup is a new process, so
#: the spacing between lookups is kept here: at least its 1 s index interval.
LOOKUP_GAP = 1.0
_last_lookup_ended = 0.0


class RefusedError(RuntimeError):
    """Common Crawl refused us (403): its rate limiting, not a missing page."""

    def __init__(self, detail: str, at: float | None = None):
        """Keep when the refusal came, so a pause runs from then.

        Args:
            detail: The message.
            at: Unix time of the refusal; None means now.
        """
        super().__init__(detail)
        self.at = time.time() if at is None else at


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


def refused_at() -> float:
    """When Common Crawl last refused us, here or in another process.

    Returns:
        float: A Unix time, or 0 if it never has.
    """
    try:
        on_disk = float(REFUSED_FILE.read_text())
    except (OSError, ValueError):
        on_disk = 0.0
    return max(_refused_at, on_disk)


def paused_until(block_pause: float) -> float:
    """When Common Crawl may next be asked, as a Unix time.

    Args:
        block_pause: Seconds to wait after a refusal (``commoncrawl_block_pause``).

    Returns:
        float: The later of this process's timeout pause and the end of the wait
        after the last refusal.
    """
    if block_pause == 0:
        # Refusals ignored, including one recorded ahead of this clock.
        return _paused_until
    refused = refused_at()
    return max(_paused_until, refused + block_pause if refused else 0.0)


def pause(seconds: float) -> None:
    """Stop asking Common Crawl for a while, in this process.

    Args:
        seconds: How long.
    """
    global _paused_until
    _paused_until = max(_paused_until, time.time() + seconds)


def record_refusal(at: float, wait: float = 1.0) -> bool:
    """Record, here and on disk for other processes, that Common Crawl refused us.

    Args:
        at: Unix time of the refusal. The time it is handled would stretch the pause
            by however long the answer took to arrive.
        wait: Longest wait, in seconds, for another process's write to finish.

    Returns:
        bool: Whether it reached the disk. If not, only this process pauses.
    """
    from filelock import FileLock

    global _refused_at
    _refused_at = max(_refused_at, at)
    try:
        REFUSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        # Read, compare and replace under one lock: two processes recording at once
        # could otherwise leave the earlier refusal on disk, shortening the pause.
        # filelock's Timeout is an OSError.
        # Held for one read and one rename, so a second's wait is plenty.
        with FileLock(
            REFUSED_FILE.with_name(f"{REFUSED_FILE.name}.lock"), timeout=wait
        ):
            latest = max(at, refused_at())
            # Written whole and renamed, so a reader never sees half a number.
            partial = REFUSED_FILE.with_name(f"{REFUSED_FILE.name}.{os.getpid()}")
            partial.write_text(str(latest))
            partial.replace(REFUSED_FILE)
        _refused_at = max(_refused_at, latest)
    except OSError as exc:
        logger.warning(f"Could not record the Common Crawl refusal: {exc}")
        return False
    return True


def _describe(exc: BaseException) -> str:
    """Say what went wrong without the request's URL.

    The index is asked about the page by URL, query string included, and requests
    puts that URL in its error messages; a query can carry a token.

    Args:
        exc: The error.

    Returns:
        str: Its type, and the HTTP status when there is one.
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return f"{type(exc).__name__} (HTTP {status})" if status else type(exc).__name__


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
        if exc.response is not None and exc.response.status_code == 403:
            raise RefusedError("the index answered 403") from exc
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
        out = await asyncio.wait_for(proc.stdout.read(), seconds)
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
        raise RefusedError(answer["detail"], answer.get("at"))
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
        # Recorded here, the moment it is known, in case the parent kills this process
        # before it reads the answer -- but without waiting on the lock: a wait could
        # outlast the deadline and turn the refusal into a timeout. The parent records
        # it again, waiting, once it has the answer.
        record_refusal(exc.at, wait=0)
        answer = {"kind": "refused", "detail": str(exc), "at": exc.at}
    except Exception as exc:
        answer = {"kind": "error", "detail": _describe(exc)}
    # Bytes, not text: the inherited stdout encoding (PYTHONIOENCODING) must not
    # change what the parent reads.
    sys.stdout.buffer.write(json.dumps(answer).encode("utf-8"))
    sys.stdout.buffer.flush()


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
        # Settled here, before the lock: no lookup runs, so the timeout count is not
        # reset as if Common Crawl had answered.
        if _index_key(url) is None:
            result.error = "Common Crawl's index cannot be asked about this URL's port"
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result
        # cdx-toolkit makes its own requests and cannot be pointed at a proxy, so a
        # run confined to one does not reach Common Crawl at all.
        if self.config.proxy_server.strip():
            result.error = "Common Crawl is not used when proxy_server is set"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        while not _one_at_a_time.acquire(blocking=False):
            await asyncio.sleep(0.05)
        try:
            return await self._fetch_locked(url, result)
        finally:
            _one_at_a_time.release()

    async def _fetch_locked(self, url: str, result: FetchResult) -> FetchResult:
        """The lookup, with the lock held.

        Args:
            url: The page.
            result: The record to fill.

        Returns:
            FetchResult: The outcome.
        """
        # Checked with the lock held, so a refusal the previous lookup met counts.
        until = paused_until(self.config.commoncrawl_block_pause)
        if time.time() < until:
            result.error = f"Common Crawl paused until {time.ctime(until)}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result

        global _last_lookup_ended, _timeouts_in_a_row
        await asyncio.sleep(
            max(0.0, _last_lookup_ended + LOOKUP_GAP - time.monotonic())
        )
        # Again after the gap: another process may have met a refusal meanwhile.
        until = paused_until(self.config.commoncrawl_block_pause)
        if time.time() < until:
            result.error = f"Common Crawl paused until {time.ctime(until)}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        config = self.config
        try:
            found = await _lookup(
                url,
                config.commoncrawl_crawls,
                config.commoncrawl_timeout,
                config.max_page_bytes,
            )
        except TimeoutError:
            _timeouts_in_a_row += 1
            if _timeouts_in_a_row >= config.commoncrawl_max_timeouts:
                _timeouts_in_a_row = 0
                pause(config.commoncrawl_timeout_pause)
                logger.warning(
                    f"{config.commoncrawl_max_timeouts} Common Crawl lookups in a row "
                    f"took over {config.commoncrawl_timeout:.0f}s; not asking it again "
                    f"for {config.commoncrawl_timeout_pause:.0f}s"
                )
            else:
                logger.warning(
                    f"Common Crawl took over {config.commoncrawl_timeout:.0f}s for "
                    f"{domain_of(url)}; skipping it"
                )
            result.error = "Common Crawl lookup timed out"
            result.error_code = ErrorCode.TIMEOUT.value
            return result
        except TooLargeError as exc:
            _timeouts_in_a_row = 0
            result.snapshot_timestamp = exc.timestamp
            result.error = str(exc)
            result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
            return result
        except RefusedError as exc:
            _timeouts_in_a_row = 0
            shared = record_refusal(exc.at)
            logger.warning(
                f"Common Crawl refused us (403); not asking it again for "
                f"{config.commoncrawl_block_pause:.0f}s (commoncrawl_block_pause)"
                + ("" if shared else " in this process only")
            )
            result.error = "Common Crawl refused the request (403)"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        except RuntimeError as exc:
            # Raised by _lookup with the child's own description, already URL-free.
            result.error = f"Common Crawl error: {exc}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        except Exception as exc:
            result.error = f"Common Crawl error: {_describe(exc)}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        finally:
            _last_lookup_ended = time.monotonic()

        _timeouts_in_a_row = 0
        if found is None:
            result.error = "no Common Crawl capture of the page"
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result
        html, result.snapshot_timestamp, _captured = found
        if not read_capture(result, html, "Common Crawl capture"):
            return result
        result.success = True
        logger.info(
            f"Common Crawl {domain_of(url)} from {result.snapshot_timestamp} "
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
