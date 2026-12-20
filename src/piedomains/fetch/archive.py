"""Archived pages from archive.org, through the wayback library."""

import asyncio
import functools
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright
from wayback import (  # pyright: ignore[reportMissingImports]
    CdxRecord,
    Mode,
    RateLimit,
    WaybackClient,
    WaybackSession,
)
from wayback.exceptions import (  # pyright: ignore[reportMissingImports]
    BlockedByRobotsError,
    BlockedSiteError,
    MementoPlaybackError,
    NoMementoError,
    RateLimitError,
    WaybackException,
    WaybackRetryError,
)

from ..inputs import archive_date, positive_count
from ..logs import get_logger
from ..urls import domain_of, is_fetchable, page_url
from .base import BaseFetcher, FetchResult
from .blocking import detect_block, is_thin

logger = get_logger()


# archive.org answering 5xx says it is struggling, not that it has no capture. The
# wayback client reports it as "503 Server Error: ..." from the CDX search and as
# "503 error while loading memento ..." from playback, and only wraps timeouts in
# WaybackRetryError.
_ARCHIVE_SERVER_ERROR = re.compile(r"\b5\d\d (?:server )?error\b", re.IGNORECASE)


@functools.cache
def _shared_limit(calls_per_second: float) -> RateLimit:
    """Return the one limiter for a rate, shared by every session that uses it.

    Args:
        calls_per_second: The rate.

    Returns:
        RateLimit: A limiter shared across sessions and threads.
    """
    return RateLimit(calls_per_second)


class ArchiveFetcher(BaseFetcher):
    """Fetch historical snapshots from archive.org via the CDX + Memento APIs.

    Snapshot discovery, closest-date matching, rate limiting and backoff are
    delegated to the ``wayback`` library rather than hand-rolled. Two playback
    modes are used deliberately:

    * **text/HTML** uses ``Mode.original`` (the ``id_`` suffix) — the raw
      capture, with no injected Wayback JavaScript and no rewritten URLs, so no
      browser and no toolbar-stripping are needed.
    * **screenshots** use the ``if_`` suffix, which suppresses the toolbar but
      keeps asset references pointing at archived copies, so the page still
      renders as it did. ``id_`` would screenshot a page stripped of its CSS
      and images.

    Only captures with HTTP status 200 are considered; a domain whose only
    captures are redirects or error pages fails loudly rather than having an
    archived 404 classified as content.
    """

    def __init__(
        self,
        target_date: str | datetime,
        max_parallel: int | None = None,
        max_age_days: int | None = None,
    ):
        """Initialize archive fetcher.

        Args:
            target_date: Target date as 'YYYYMMDD' string or datetime object
            max_parallel: Maximum concurrent snapshot fetches
            max_age_days: Reject a capture further than this many days from
                ``target_date``. ``None`` (the default) accepts whatever the
                search window returns, which is what a deliberate historical
                request wants. The bot-wall fallback sets it, because a capture
                from years ago is not a stand-in for the live page. ``0`` means
                same-day captures only.

        Raises:
            ValueError: If the date, ``max_parallel`` or ``max_age_days`` is invalid.
        """
        super().__init__()
        date = archive_date(target_date)
        if date is None:
            raise ValueError("target_date is required")
        self.target_date = date
        self.target = datetime.strptime(date, "%Y%m%d").replace(tzinfo=UTC)
        self.max_parallel = positive_count(
            "max_parallel", max_parallel, self.config.archive_max_parallel
        )
        if max_age_days is not None and max_age_days < 0:
            raise ValueError(f"max_age_days must be 0 or more, got {max_age_days}")
        self.search_window = timedelta(days=self.config.archive_window_days)
        self.max_age = (
            timedelta(days=max_age_days) if max_age_days is not None else None
        )
        self._session_kwargs = {
            "retries": self.config.archive_retries,
            "backoff": self.config.archive_backoff,
            "timeout": self.config.archive_timeout,
            "user_agent": self.config.user_agent,
            # A number makes a fresh limiter per session, and a session is
            # opened per lookup, so pages were never spaced. wayback's docs:
            # share one RateLimit to share the limit.
            "search_calls_per_second": _shared_limit(self.config.archive_search_rate),
            "memento_calls_per_second": _shared_limit(self.config.archive_memento_rate),
        }

    def _client(self) -> WaybackClient:
        """Build a rate-limited Wayback client.

        Returns:
            WaybackClient: A client configured from the archive settings.
        """
        session = WaybackSession(**self._session_kwargs)
        proxy = self.config.proxy_server.strip()
        if proxy:
            # requests lets HTTPS_PROXY and friends override session.proxies,
            # which would route around the egress proxy this setting names.
            session.trust_env = False
            session.proxies = {"http": proxy, "https": proxy}
        return WaybackClient(session=session)

    def iframe_url(self, record: CdxRecord) -> str:
        """Build the ``if_`` playback URL used for screenshots.

        Args:
            record: The CDX record to render.

        Returns:
            str: A Wayback URL that renders without the toolbar but with
            archived assets intact.
        """
        stamp = record.timestamp.strftime("%Y%m%d%H%M%S")
        return f"https://web.archive.org/web/{stamp}if_/{record.original}"

    def find_closest_record(self, url: str) -> CdxRecord | None:
        """Find the status-200 capture nearest the target date.

        Args:
            url: URL or bare domain to look up.

        Returns:
            The nearest ``CdxRecord``, or ``None`` if the domain has no usable
            capture in the search window.
        """
        with self._client() as client:
            records = list(
                client.search(
                    url,
                    from_date=self.target - self.search_window,
                    # To the end of the last day: midnight alone leaves it out.
                    to_date=self.target
                    + self.search_window
                    + timedelta(days=1, seconds=-1),
                    filter_field="statuscode:200",
                    collapse="timestamp:8",
                )
            )
        if not records:
            return None
        # Nearest day first: measured from midnight alone, 23:00 the day before beats
        # noon on the day asked for.
        return min(
            records, key=lambda r: (self._days_away(r), abs(r.timestamp - self.target))
        )

    def _days_away(self, record: CdxRecord) -> int:
        """Calendar days between a capture and the target date.

        Args:
            record: The capture.

        Returns:
            int: 0 for any time on the target day.
        """
        return abs((record.timestamp.date() - self.target.date()).days)

    def _fetch_html(self, url: str) -> tuple[CdxRecord | None, str, str]:
        """Retrieve the raw archived HTML for a URL.

        Args:
            url: URL or bare domain to fetch.

        Returns:
            tuple: ``(record, html, error)``; ``record`` is ``None`` when no
            usable capture exists, and ``error`` then says why.
        """
        record = self.find_closest_record(url)
        if record is None:
            return None, "", f"no 200 capture near {self.target_date}"

        # Refuse a capture too far from the target rather than passing a page
        # from years ago off as the current site.
        if self.max_age is not None and self._days_away(record) > self.max_age.days:
            stamp = record.timestamp.strftime("%Y-%m-%d")
            return (
                None,
                "",
                f"nearest 200 capture is {stamp}, older than the "
                f"{self.max_age.days}-day limit",
            )

        with self._client() as client:
            memento = client.get_memento(record, mode=Mode.original)
            if memento is None:
                # CDX listed the capture but playback returned nothing; treat it
                # as "no usable snapshot" rather than dereferencing None.
                return (
                    None,
                    "",
                    f"capture {record.timestamp:%Y%m%d%H%M%S} would not play back",
                )
            try:
                return record, memento.text, ""
            finally:
                memento.close()

    async def _screenshot(self, record: CdxRecord, screenshot_path: str) -> str:
        """Render the archived page and write a screenshot.

        Args:
            record: The CDX record to render.
            screenshot_path: Where to write the PNG.

        Returns:
            str: The screenshot path on success, or ``""`` on failure.
        """
        timeout = self.config.playwright_timeout
        try:
            async with async_playwright() as p:
                browser = await self._launch(p)
                try:
                    context = await browser.new_context(
                        **self._context_kwargs(), **self._proxy_kwargs()
                    )
                    page = await context.new_page()

                    # archive.org serves assets slowly; fonts and media are not
                    # needed for a layout screenshot and were the dominant cause
                    # of "waiting for fonts to load" screenshot timeouts.
                    async def _block_heavy(route):
                        if route.request.resource_type in {
                            "font",
                            "media",
                            "websocket",
                            "manifest",
                        }:
                            await route.abort()
                        else:
                            await route.continue_()

                    await page.route("**/*", _block_heavy)

                    await page.goto(
                        self.iframe_url(record),
                        wait_until="domcontentloaded",
                        timeout=timeout,
                    )
                    await page.wait_for_timeout(self.config.archive_render_settle_ms)
                    Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
                    await page.screenshot(
                        path=screenshot_path,
                        full_page=False,
                        type="png",
                        animations="disabled",
                        timeout=self.config.archive_screenshot_timeout,
                    )
                    return screenshot_path
                finally:
                    await browser.close()
        except Exception as e:  # screenshots are best-effort
            logger.warning(f"Archive screenshot failed for {record.original}: {e}")
            return ""

    async def fetch_single(
        self, url: str, screenshot_path: str | None = None
    ) -> FetchResult:
        """Fetch one archived page's HTML, text and optional screenshot.

        Args:
            url: URL or bare domain to fetch.
            screenshot_path: Where to write the screenshot, if wanted.

        Returns:
            FetchResult: The fetch outcome, carrying the realized
            ``snapshot_timestamp``.
        """
        from ..extract.text import TextProcessor, neutralize_marks
        from ..outcomes import ErrorCode

        url = page_url(url)
        result = FetchResult(url=url, success=False, source="archive")
        if not is_fetchable(url):
            result.error = "not an http or https URL on a valid host"
            result.error_code = ErrorCode.INVALID_DOMAIN.value
            return result
        try:
            record, html, why = await asyncio.to_thread(self._fetch_html, url)
        except RateLimitError as e:
            result.error = f"archive.org rate limited: {e}"
            result.error_code = ErrorCode.ARCHIVE_RATE_LIMITED.value
            return result
        except (BlockedByRobotsError, BlockedSiteError) as e:
            result.error = f"archive.org blocked this URL: {e}"
            result.error_code = ErrorCode.ROBOTS_BLOCKED.value
            return result
        except (NoMementoError, MementoPlaybackError) as e:
            result.error = f"no usable capture near {self.target_date}: {e}"
            result.error_code = (
                ErrorCode.CONNECTION_ERROR.value
                if _ARCHIVE_SERVER_ERROR.search(str(e))
                else ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            )
            return result
        except WaybackRetryError as e:
            # Retries ran out on timeouts or 5xx: archive.org never said whether it has
            # a capture. Reporting no_archive_snapshot turned a live timeout into a
            # permanent cannot_classify.
            result.error = f"archive.org unreachable: {e}"
            result.error_code = ErrorCode.CONNECTION_ERROR.value
            return result
        except WaybackException as e:
            result.error = f"archive.org error: {e}"
            result.error_code = (
                ErrorCode.CONNECTION_ERROR.value
                if _ARCHIVE_SERVER_ERROR.search(str(e))
                else ErrorCode.UNKNOWN.value
            )
            return result

        if record is None:
            result.error = why
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result

        # The same limit as a live page, checked before anything parses it.
        limit = self.config.max_page_bytes
        if len(html.encode("utf-8", errors="replace")) > limit:
            result.error = f"archived page is over the {limit:,}-byte limit"
            result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
            return result

        # Nothing marks archived pages, so any overlay mark here was written by the
        # site itself; neutralize it rather than let it hide content.
        html = neutralize_marks(html)
        result.html = html
        result.text = TextProcessor.process_html_to_text(html)
        result.snapshot_timestamp = record.timestamp.strftime("%Y%m%d%H%M%S")

        # archive.org sometimes captured the bot wall rather than the site. The live
        # path checks for that; an archived copy of the same challenge was classified
        # as the site's content.
        blocked = detect_block(html, domain=domain_of(url))
        if blocked:
            result.success = False
            result.error = (
                f"archived capture {result.snapshot_timestamp} is a {blocked.reason}"
            )
            result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
            return result

        # The same floor the live path applies. It was missing here because archived text
        # is fetched as raw HTML rather than rendered, so it never passes through
        # `_extract_from_page` where the live check lives -- and a capture of a dead site
        # is often a stub. sapphirecasino.com came back as a "success" from a 114-byte
        # capture with 4 characters of text, which is a blank screenshot and a blank
        # document presented as data.
        #
        # Unlike the live path, this one still fails outright rather than keeping the
        # screenshot. The asymmetry is the point: a live page with no text usually
        # renders fine and is real input for the image model, whereas a 114-byte capture
        # has nothing to render -- the screenshot would be as empty as the text.
        floor = self.config.min_tokens
        if is_thin(result.text, min_tokens=floor):
            result.success = False
            result.error = (
                f"archived capture {result.snapshot_timestamp} has only "
                f"{len(result.text.split())} words, below the {floor}-word floor"
            )
            result.error_code = ErrorCode.THIN_CONTENT.value
            logger.warning(
                f"{url}: {result.error}",
                extra={
                    "domain": domain_of(url),
                    "stage": "fetch",
                    "error_code": ErrorCode.THIN_CONTENT.value,
                    "snapshot_timestamp": result.snapshot_timestamp,
                },
            )
            return result

        soup = BeautifulSoup(html, "html.parser")
        if soup.title and soup.title.string:
            result.title = soup.title.string.strip()
        meta = soup.find("meta", attrs={"name": "description"})
        if meta is not None:
            result.meta_description = str(meta.get("content") or "")

        if screenshot_path:
            result.screenshot_path = await self._screenshot(record, screenshot_path)

        result.success = True
        logger.info(
            f"Archived {url} from {result.snapshot_timestamp} "
            f"({len(html)} bytes, {len(result.text)} chars of text)",
            extra={"domain": url, "snapshot_timestamp": result.snapshot_timestamp},
        )
        return result

    async def fetch_batch(
        self, urls: list[str], screenshot_paths: list[str]
    ) -> list[FetchResult]:
        """Fetch several archived pages, bounded by ``max_parallel``.

        Args:
            urls: URLs or bare domains to fetch.
            screenshot_paths: Where each URL's screenshot goes, aligned with ``urls``.

        Returns:
            list[FetchResult]: One result per URL, in input order.
        """
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def one(url: str, shot: str) -> FetchResult:
            async with semaphore:
                return await self.fetch_single(url, shot)

        results = await asyncio.gather(
            *(one(u, p) for u, p in zip(urls, screenshot_paths, strict=True)),
            return_exceptions=True,
        )
        final: list[FetchResult] = []
        for url, item in zip(urls, results, strict=True):
            if isinstance(item, BaseException):
                from ..outcomes import classify_exception

                final.append(
                    FetchResult(
                        url=url,
                        success=False,
                        error=str(item),
                        error_code=classify_exception(item).value,
                    )
                )
            else:
                final.append(item)
        return final
