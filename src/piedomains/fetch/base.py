"""What every fetcher shares: result record, settings, checks and fallbacks."""

import asyncio
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from playwright.async_api import Browser, Playwright
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from ..config import get_config
from ..logs import get_logger
from ..outcomes import ErrorCode
from ..urls import domain_of, host_key, is_fetchable, page_url

if TYPE_CHECKING:
    from .commoncrawl import CommonCrawlFetcher

logger = get_logger()


#: Live-fetch verdicts the archive can answer. A bot wall is the motivating
#: case, but a timeout or a refused connection leaves us equally without a page,
#: and archive.org is just as good an answer there.
_ARCHIVE_RECOVERABLE: frozenset[str] = frozenset(
    {
        ErrorCode.BOT_BLOCKED.value,
        ErrorCode.TIMEOUT.value,
        ErrorCode.CONNECTION_ERROR.value,
        ErrorCode.DNS_ERROR.value,
        ErrorCode.HTTP_ERROR.value,
        # Reading the archived copy sidesteps a broken certificate without
        # turning verification off for the live site.
        ErrorCode.TLS_ERROR.value,
    }
)

#: Common Crawl outcomes that say nothing about whether it holds the page.
_UNANSWERED: frozenset[str] = frozenset(
    {ErrorCode.TIMEOUT.value, ErrorCode.CONNECTION_ERROR.value}
)

#: Verdicts Common Crawl may answer: everything archive.org may, plus a robots.txt
#: refusal. Common Crawl's own crawler obeys robots.txt for itself, so a capture it
#: holds was taken with the site's permission; reading it from Common Crawl's public
#: dataset asks nothing of the site.
_COMMONCRAWL_RECOVERABLE: frozenset[str] = _ARCHIVE_RECOVERABLE | {
    ErrorCode.ROBOTS_BLOCKED.value
}


@dataclass
class FetchResult:
    """Result from a single fetch operation."""

    url: str
    success: bool
    html: str = ""
    text: str = ""  # Clean extracted text
    screenshot_path: str = ""
    title: str = ""
    meta_description: str = ""
    error: str = ""
    #: Stable reason this fetch failed, from :class:`piedomains.outcomes.ErrorCode`.
    error_code: str = ""
    #: For archive fetches, the capture actually used (``YYYYMMDDHHMMSS``). The
    #: requested date is not echoed here — this is what was really retrieved.
    snapshot_timestamp: str = ""
    #: Where the content came from: ``live``, ``archive`` or ``commoncrawl``. A live
    #: fetch that hit a bot wall and was recovered from a third party reports that
    #: party, so a caller can tell which rows are not the site as it stands today.
    source: str = "live"
    #: When the archive fallback ran and failed, the archive's own error code.
    archive_error_code: str = ""
    commoncrawl_status: str | None = None


def read_capture(result: FetchResult, html: str, label: str) -> bool:
    """Fill ``result`` from a third party's stored copy of a page, or say why not.

    The checks a live page gets in the browser, applied to raw HTML from archive.org
    or Common Crawl: the size limit, overlay marks, a captured bot wall, and the
    thin-text floor. A capture of a dead site is often a stub -- sapphirecasino.com
    came back from archive.org as 114 bytes with 4 characters of text -- and a
    third party sometimes captured the bot wall rather than the site.

    Args:
        result: The record to fill; ``snapshot_timestamp`` set by the caller.
        html: The captured page.
        label: How the capture is named in errors, e.g. ``"archived capture"``.

    Returns:
        bool: True when the page is usable. False leaves ``error`` and
        ``error_code`` set and ``success`` False.
    """
    from bs4 import BeautifulSoup

    from ..extract.text import TextProcessor, neutralize_marks
    from .blocking import detect_block, is_thin

    config = get_config()
    result.success = False
    if len(html.encode("utf-8", errors="replace")) > config.max_page_bytes:
        result.error = f"{label} is over the {config.max_page_bytes:,}-byte limit"
        result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
        return False

    # Nothing marks stored pages, so any overlay mark here was written by the site
    # itself; neutralize it rather than let it hide content.
    html = neutralize_marks(html)
    result.html = html
    result.text = TextProcessor.process_html_to_text(html)

    blocked = detect_block(html, domain=domain_of(result.url))
    if blocked:
        result.error = f"{label} {result.snapshot_timestamp} is a {blocked.reason}"
        result.error_code = ErrorCode.NO_ARCHIVE_SNAPSHOT.value
        return False

    # Unlike the live path, a thin capture fails outright rather than keeping the
    # screenshot: a live page with no text usually renders fine and is real input for
    # the image model, whereas a 114-byte capture has nothing to render.
    if is_thin(result.text, min_tokens=config.min_tokens):
        result.error = (
            f"{label} {result.snapshot_timestamp} has only "
            f"{len(result.text.split())} words, below the {config.min_tokens}-word floor"
        )
        result.error_code = ErrorCode.THIN_CONTENT.value
        logger.warning(
            f"{result.url}: {result.error}",
            extra={
                "domain": domain_of(result.url),
                "stage": "fetch",
                "error_code": ErrorCode.THIN_CONTENT.value,
                "snapshot_timestamp": result.snapshot_timestamp,
            },
        )
        return False

    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        result.title = soup.title.string.strip()
    meta = soup.find("meta", attrs={"name": "description"})
    if meta is not None:
        result.meta_description = str(meta.get("content") or "")
    return True


class BrowserLaunchError(RuntimeError):
    """Chromium did not start, so no page was asked for."""

    def __init__(self, message: str, error_code: ErrorCode):
        """Record why.

        Args:
            message: What happened, and the command that fixes it if one does.
            error_code: The code for every page that needed this browser.
        """
        super().__init__(message)
        self.error_code = error_code


def _playwright_command(arguments: str) -> str:
    """A Playwright command for this interpreter, quoted for the system's shell.

    A ``playwright`` on the path can be another version and install the wrong build.

    Args:
        arguments: What follows ``playwright``.

    Returns:
        str: The command.
    """
    python = (
        subprocess.list2cmdline([sys.executable])
        if sys.platform == "win32"
        else shlex.quote(sys.executable)
    )
    return f"{python} -m playwright {arguments}"


class BaseFetcher:
    """Base class for content fetchers with security validation."""

    #: Concurrent fetches; each subclass resolves it from its own setting.
    max_parallel: int

    def __init__(self):
        """Initialize fetcher with the current settings."""
        self.config = get_config()
        self.commoncrawl: CommonCrawlFetcher | None = None

    async def _launch(self, playwright: Playwright) -> Browser:
        """Start Chromium.

        Each Playwright version runs only its own Chromium build, so upgrading
        Playwright leaves the installed one unusable until the new one is fetched.

        Args:
            playwright: The running Playwright driver.

        Returns:
            Browser: The browser.

        Raises:
            BrowserLaunchError: If Chromium does not start.
        """
        try:
            # No automation-hiding flag: blocking.py states this project detects bot
            # walls and falls back to archive.org rather than evading them.
            return await playwright.chromium.launch(
                headless=self.config.playwright_headless
            )
        except PlaywrightError as exc:
            if "Executable doesn't exist" in exc.message:
                raise BrowserLaunchError(
                    "The Chromium this version of Playwright needs is not installed. "
                    f"Run: {_playwright_command('install chromium')}",
                    ErrorCode.BROWSER_MISSING,
                ) from exc
            if "Host system is missing dependencies" in exc.message:
                raise BrowserLaunchError(
                    "System libraries Chromium needs are not installed. "
                    f"Run: {_playwright_command('install-deps chromium')}",
                    ErrorCode.BROWSER_MISSING,
                ) from exc
            # By type, not by reading the message: it is a log full of local paths, and
            # the message rules are for failures of a site.
            slow = isinstance(exc, PlaywrightTimeoutError)
            raise BrowserLaunchError(
                str(exc), ErrorCode.TIMEOUT if slow else ErrorCode.UNKNOWN
            ) from exc

    def _proxy_kwargs(self) -> dict:
        """Proxy settings for a browser context, if one is configured.

        The in-process address check cannot see server-side redirect hops -- Playwright
        continues them itself without creating a ``Route`` -- and cannot close the
        rebinding window between our resolution and the browser's. An egress proxy can do
        both, because the browser issues a fresh ``CONNECT`` per hop and per subresource
        and the proxy re-checks each one. Stripe's Smokescreen is built for this.

        Returns:
            dict: ``{"proxy": {...}}`` when configured, otherwise empty.
        """
        server = self.config.proxy_server.strip()
        return {"proxy": {"server": server}} if server else {}

    def _context_kwargs(self) -> dict:
        """Build the browser-context settings every capture path shares.

        Three call sites used to spell this out independently, which is how they drift:
        a setting added to one is silently absent from the others, and screenshots taken
        by the batch path stop matching those taken by the single path.

        Returns:
            dict: Keyword arguments for ``browser.new_context``.
        """
        return {
            "user_agent": self.config.user_agent,
            "viewport": self.config.playwright_viewport,
            "device_scale_factor": self.config.screenshot_scale,
            # A page can trigger a file download, and Playwright accepts downloads by
            # default (to a temp folder). Nothing here needs a file from the site.
            "accept_downloads": False,
            # Service-worker requests bypass page.route, and with it the resource
            # blocking and the address guard (netsafety.py lists this gap).
            "service_workers": "block",
        }

    async def fetch_single(
        self, url: str, screenshot_path: str | None = None
    ) -> FetchResult:
        """Fetch HTML, text and (optionally) a screenshot for one URL.

        Args:
            url: URL to fetch.
            screenshot_path: Where to write the screenshot, if wanted.

        Returns:
            FetchResult: The fetch outcome.

        Raises:
            NotImplementedError: Always; subclasses provide the implementation.
        """
        raise NotImplementedError

    async def fetch_batch(
        self, urls: list[str], screenshot_paths: list[str]
    ) -> list[FetchResult]:
        """Fetch several URLs concurrently.

        Args:
            urls: URLs to fetch.
            screenshot_paths: Where each URL's screenshot goes, aligned with ``urls``.
                The caller owns the cache layout; a fetcher that named files itself
                keyed them by domain, so two pages of one site overwrote each other.

        Returns:
            list[FetchResult]: One result per URL, in input order.

        Raises:
            NotImplementedError: Always; subclasses provide the implementation.
        """
        raise NotImplementedError

    async def _archive_fallback(
        self, result: FetchResult, screenshot_path: str | None = None
    ) -> FetchResult:
        """Recover a page the live fetch could not get, from archive.org.

        DataDome, Cloudflare and Akamai fingerprint headless Chromium itself, so
        no amount of header tuning gets past them. archive.org already holds
        these pages, which is the answer that does not involve evading anyone.
        The same applies to a domain that simply timed out.

        Captures older than ``archive_max_age_days`` are refused: a page from
        years ago is not a stand-in for the site as it stands today.

        Args:
            result: The live fetch outcome. Returned unchanged unless the live
                fetch failed for a reason the archive can answer.
            screenshot_path: Where to write the archived screenshot, if wanted.

        Returns:
            FetchResult: The archived content on success, otherwise ``result``
            with its verdict sharpened to say what the archive offered.
        """
        if result.error_code not in _ARCHIVE_RECOVERABLE:
            return result
        if not self.config.archive_fallback or not self._may_share(result.url):
            return result

        domain = domain_of(result.url)
        max_age = self.config.archive_max_age_days
        from .archive import ArchiveFetcher

        try:
            fetcher = ArchiveFetcher(
                datetime.now(UTC).strftime("%Y%m%d"),
                max_parallel=1,
                max_age_days=max_age,
            )
            recovered = await fetcher.fetch_single(result.url, screenshot_path)
        except Exception as e:  # the block verdict is the fallback's fallback
            logger.warning(
                f"{domain}: archive.org fallback failed: {e}",
                extra={"domain": domain, "stage": "fetch"},
            )
            return result

        if not recovered.success:
            logger.warning(
                f"{domain}: live fetch failed and archive.org has nothing usable "
                f"({recovered.error})",
                extra={"domain": domain, "stage": "fetch", "source": "archive"},
            )
            result.error = f"{result.error}; {recovered.error}"
            result.archive_error_code = recovered.error_code
            # Only a definitive "the archive does not have this" is terminal.
            # archive.org being rate-limited or unreachable says nothing about
            # the domain, so that stays retryable rather than being frozen into
            # a verdict the caller cannot act on.
            if recovered.error_code == ErrorCode.NO_ARCHIVE_SNAPSHOT.value:
                result.error_code = ErrorCode.CANNOT_CLASSIFY.value
            return result

        logger.info(
            f"{domain}: live fetch failed, recovered from archive.org capture "
            f"{recovered.snapshot_timestamp}",
            extra={
                "domain": domain,
                "stage": "fetch",
                "source": "archive",
                "snapshot_timestamp": recovered.snapshot_timestamp,
            },
        )
        # Keep the caller's URL rather than the archive playback URL, so cache
        # keys and result rows stay keyed on the domain that was asked for.
        recovered.url = result.url
        return recovered

    def _may_share(self, url: str) -> bool:
        """Whether a URL may be sent to a third party (archive.org, Common Crawl).

        A URL carrying a user name or password, or an internal host the caller
        exempted from the address check, is not.

        Args:
            url: The URL the live fetch tried.

        Returns:
            bool: True when it may be sent.
        """
        parts = urlsplit(url)
        if parts.username or parts.password:
            return False
        host = host_key(parts.hostname or "").strip("[]")
        return host not in self._address_guard().allow_hosts

    async def _commoncrawl_fallback(
        self, result: FetchResult, live_code: str
    ) -> FetchResult:
        """Recover a page neither the live fetch nor archive.org could get.

        Text only: Common Crawl stores pages, not renderings. A failure leaves the
        verdict as it was -- archive.org's when it ran, the live fetch's otherwise.

        Args:
            result: The outcome so far.
            live_code: The live fetch's own error code, before archive.org ran.

        Returns:
            FetchResult: The captured page on success, otherwise ``result``.
        """
        if result.success or live_code not in _COMMONCRAWL_RECOVERABLE:
            return result
        if not self.config.commoncrawl_fallback or not self._may_share(result.url):
            return result
        from .commoncrawl import CommonCrawlFetcher

        domain = domain_of(result.url)
        if self.commoncrawl is None:
            self.commoncrawl = CommonCrawlFetcher()
        recovered = await self.commoncrawl.fetch_single(result.url)
        result.commoncrawl_status = recovered.commoncrawl_status
        if not recovered.success:
            logger.debug(
                f"{domain}: Common Crawl fallback failed ({recovered.error})",
                extra={"domain": domain, "stage": "fetch", "source": "commoncrawl"},
            )
            result.error = f"{result.error}; {recovered.error}"
            # archive.org's miss made the verdict terminal before Common Crawl was
            # asked. If Common Crawl could not answer at all (timeout, refusal, pause),
            # the question is still open, so the live verdict, which says whether to
            # retry, comes back.
            if (
                result.error_code == ErrorCode.CANNOT_CLASSIFY.value
                and recovered.error_code in _UNANSWERED
            ):
                result.error_code = live_code
            return result
        logger.info(
            f"{domain}: recovered from Common Crawl capture "
            f"{recovered.snapshot_timestamp}",
            extra={
                "domain": domain,
                "stage": "fetch",
                "source": "commoncrawl",
                "snapshot_timestamp": recovered.snapshot_timestamp,
            },
        )
        recovered.url = result.url
        return recovered

    async def _fallback(
        self, result: FetchResult, screenshot_path: str | None = None
    ) -> FetchResult:
        """Try archive.org, then Common Crawl, for a page the live fetch could not get.

        Args:
            result: The live fetch outcome.
            screenshot_path: Where to write the archived screenshot, if wanted.

        Returns:
            FetchResult: The first usable copy, otherwise the sharpened verdict.
        """
        live_code = result.error_code
        result = await self._archive_fallback(result, screenshot_path)
        return await self._commoncrawl_fallback(result, live_code)

    def _politeness(self) -> tuple:
        """Robots cache and throttle for this fetcher, built on first use.

        Built lazily rather than in ``__init__`` because every public entry point creates
        a fresh event loop, and an ``asyncio.Lock`` bound to a dead loop raises when
        awaited from a new one.

        Returns:
            tuple: ``(RobotsCache, HostThrottle)``.
        """
        if getattr(self, "_politeness_state", None) is None:
            from .politeness import HostThrottle, RobotsCache

            config = self.config
            self._politeness_state = (
                RobotsCache(
                    user_agent=config.user_agent,
                    timeout=config.http_timeout,
                    proxy=config.proxy_server.strip(),
                    check=self._address_check,
                ),
                HostThrottle(
                    delay=config.crawl_delay,
                    max_concurrent=config.max_concurrent_fetches,
                ),
            )
        return self._politeness_state

    def _address_guard(self):
        """Address guard for this fetcher, built on first use.

        Unlike ``_politeness``, the lazy construction here is only for symmetry -- the
        guard holds a plain dict and is loop-agnostic.

        Returns:
            AddressGuard: The shared guard.
        """
        if getattr(self, "_address_guard_state", None) is None:
            from .netsafety import AddressGuard

            config = self.config
            self._address_guard_state = AddressGuard(
                # Normalized like the hosts they are compared with, so `bücher.de`
                # matches the punycode host a URL is fetched by.
                allow_hosts=frozenset(
                    host_key(h).strip("[]") for h in config.allow_hosts if h.strip()
                ),
                ttl=config.address_cache_ttl,
                timeout=config.dns_timeout,
            )
        return self._address_guard_state

    async def _address_check(
        self, url: str, *, subresource: bool = False
    ) -> str | None:
        """Whether this URL names a page, and resolves somewhere we may fetch.

        Args:
            url: The URL about to be fetched.
            subresource: The page asked for this, not the caller. A public IP address
                is then allowed: nothing to classify, but a normal place for an image.

        Returns:
            str | None: ``None`` when safe, otherwise an :class:`ErrorCode` value.
        """
        # Not a question of safety, so asked even with the address check off.
        if not is_fetchable(url):
            return ErrorCode.INVALID_DOMAIN.value
        if not self.config.check_addresses:
            return None
        from .netsafety import check_url

        try:
            return await check_url(
                url, guard=self._address_guard(), allow_ip=subresource
            )
        except Exception:  # a broken guard must not silently allow
            return ErrorCode.PRIVATE_ADDRESS.value

    async def _robots_allow(self, url: str) -> bool:
        """Whether robots.txt permits fetching this URL.

        Args:
            url: The URL about to be fetched.

        Returns:
            bool: True when permitted, or when robots compliance is switched off.
        """
        if not self.config.obey_robots:
            return True
        robots, _ = self._politeness()
        try:
            return await robots.allowed(url)
        except Exception:  # never let the robots check itself break a fetch
            return True

    async def _be_polite(self, url: str) -> None:
        """Wait until it is polite to request this URL.

        Args:
            url: The URL about to be fetched.
        """
        robots, throttle = self._politeness()
        delay = None
        if self.config.obey_robots:
            try:
                delay = await robots.crawl_delay(url)
                cap = self.config.max_crawl_delay
                if delay is not None and delay > cap:
                    delay = cap
            except Exception:
                delay = None
        await throttle.wait(url, delay)

    def cleanup(self) -> None:
        """Release any resources held by the fetcher.

        Browsers are opened and closed inside each ``async with
        async_playwright()`` block, so there is nothing left to release; this
        exists so callers can invoke it unconditionally.
        """
        return

    def fetch_both(self, url: str, output_path: str, **kwargs) -> FetchResult:
        """Synchronously fetch HTML, text and a screenshot for one URL.

        Defined on the base class so that both live and archive fetchers expose
        it — ``DataCollector`` calls this on whatever ``get_fetcher`` returned.

        Args:
            url: URL or bare domain to fetch.
            output_path: Where to write the screenshot.
            **kwargs: Accepted for call-site compatibility; unused.

        Returns:
            FetchResult: The fetch outcome.
        """
        url = page_url(url)

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(self.fetch_single(url, output_path))
        finally:
            loop.close()
