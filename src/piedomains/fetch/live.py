"""Live pages, through a headless Chromium browser."""

import asyncio
import contextlib
import time
from dataclasses import replace
from pathlib import Path

from playwright.async_api import Page, async_playwright

from ..inputs import positive_count
from ..logs import get_logger
from ..outcomes import ErrorCode
from ..urls import domain_of, for_log, page_url
from .base import (
    _ARCHIVE_RECOVERABLE,
    BaseFetcher,
    BrowserLaunchError,
    FetchResult,
)
from .blocking import detect_block, is_thin
from .consent import (
    MARK_OVERLAYS,
    NOTICE_RE,
    ConsentHandler,
    adopt_marks,
    new_mark,
)
from .content_checks import response_refusal, url_refusal

logger = get_logger()

# archive.org's refusals were seen to last about a minute.
_ARCHIVE_FIRST_PAUSE = 60.0


def _not_loaded(url: str, exc: BrowserLaunchError) -> FetchResult:
    """The result for a page no browser could be started for.

    Args:
        url: The page.
        exc: Why the browser did not start.

    Returns:
        FetchResult: A failure with the launch's own code.
    """
    return FetchResult(
        url=url, success=False, error=str(exc), error_code=exc.error_code.value
    )


def _drop_page(result: FetchResult) -> None:
    """Forget everything read from a page that must not be used, screenshot file too.

    Args:
        result: The result to empty.
    """
    if result.screenshot_path:
        try:
            Path(result.screenshot_path).unlink(missing_ok=True)
        except OSError as e:
            logger.warning(
                f"{for_log(result.url)}: could not delete its screenshot ({e})"
            )
    result.html = result.text = result.title = result.meta_description = ""
    result.screenshot_path = ""


def _log_consent(consent: ConsentHandler | None) -> None:
    """Log what autoconsent did, without letting a logging failure undo the fetch.

    Runs after the page is read; the page drives what is logged, so an error here
    is reported and dropped rather than turning a fetched page into a failure.

    Args:
        consent: The page's handler, or ``None`` when consent handling is off.
    """
    if consent is None:
        return
    try:
        consent.log()
    except Exception as e:
        logger.warning(f"{for_log(consent.url)}: could not log consent outcome ({e})")


class PlaywrightFetcher(BaseFetcher):
    """Unified Playwright fetcher for all content extraction."""

    def __init__(self, max_parallel: int | None = None):
        """Initialize Playwright fetcher.

        Args:
            max_parallel: Pages a batch loads at once. ``None`` uses the
                ``max_parallel`` setting; below 1 raises ``ValueError``.
        """
        super().__init__()
        self.max_parallel = positive_count(
            "max_parallel", max_parallel, self.config.max_parallel
        )

    async def _configure_page(self, page: Page, url: str = "") -> ConsentHandler | None:
        """Set up a fresh page: blocking, address guard, headers and consent handler.

        Args:
            page: A page not yet navigated.
            url: The URL it will load, for the consent handler's log lines.

        Returns:
            ConsentHandler | None: The handler to settle once the page has loaded, or
            ``None`` when ``dismiss_consent`` is off.
        """
        # Block heavy resources
        blocked_resources = self.config.block_resources

        async def handle_route(route):
            if route.request.resource_type in blocked_resources:
                await route.abort()
                return
            # Every request the page makes, not only the page itself: a public page
            # can embed an image from the metadata address 169.254.169.254. Verdicts are cached
            # per host. Redirect hops and service workers never reach this handler;
            # netsafety.py says what covers those.
            target = route.request.url
            if target.startswith(("http://", "https://")) and (
                await self._address_check(target, subresource=True)
            ):
                await route.abort()
                return
            await route.continue_()

        await page.route("**/*", handle_route)

        # Block known video/streaming domains and file extensions
        video_patterns = [
            "*youtube.com/*",
            "*youtube-nocookie.com/*",
            "*vimeo.com/*",
            "*dailymotion.com/*",
            "*twitch.tv/*",
            "*netflix.com/*",
            "*hulu.com/*",
            "*.mp4",
            "*.webm",
            "*.avi",
            "*.mov",
            "*.mkv",
            "*.flv",
            "*.wmv",
            "*.m4v",
            "*.mpg",
            "*.mpeg",
            "*.3gp",
        ]

        for pattern in video_patterns:
            await page.route(pattern, lambda route: route.abort())

        # Set reasonable headers
        await page.set_extra_http_headers(
            {
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            }
        )

        if not self.config.dismiss_consent:
            return None
        consent = ConsentHandler(url)
        await consent.attach(page)
        return consent

    @staticmethod
    async def _content_after_navigation(page: Page, timeout: int) -> str:
        """Read page HTML, tolerating a redirect in flight.

        Args:
            page: The page to read.
            timeout: Navigation timeout in milliseconds.

        Returns:
            str: The page HTML, or ``""`` if it could not be read.

        Raises:
            Exception: Re-raised when the failure is not a navigation race, or
                when the retries are exhausted.
        """
        for attempt in range(3):
            try:
                return await page.content()
            except Exception as e:
                if "navigating" not in str(e).lower() or attempt == 2:
                    raise
                # Let the redirect land, then read the destination.
                with contextlib.suppress(Exception):
                    await page.wait_for_load_state(
                        "domcontentloaded", timeout=min(timeout, 10000)
                    )
                await page.wait_for_timeout(500)
        return ""

    async def _capture_screenshot(
        self, page: Page, screenshot_path: str | None, mark: str = ""
    ) -> str:
        """Write a screenshot of the loaded page, if one was asked for.

        Separate from text extraction because the two succeed independently: a
        page can render perfectly and yield almost no text, and that page is
        still the whole input to the screenshot-only classifier.

        Args:
            page: The loaded Playwright page.
            screenshot_path: Where to write the PNG, or ``None`` to skip.
            mark: The attribute this fetch marked notices with; marked elements are
                hidden in the capture. ``""`` hides nothing.

        Returns:
            str: The path written, or ``""`` if none was.
        """
        if not screenshot_path:
            return ""
        Path(screenshot_path).parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(
            path=screenshot_path,
            full_page=False,  # Just viewport for consistency
            type="png",
            # The default, "hide", hides the text caret by styling every input,
            # textarea and editable element, and leaves `style=""` behind. The text is
            # read after the screenshot, so CSS keyed on that attribute could hide the
            # very text the classifier reads. A blinking caret in a screenshot is noise
            # the image model can ignore; a changed page is not.
            caret="initial",
            # Notices marked by _mark_overlays are hidden for the capture only; the
            # page itself is not changed.
            style=f"[{mark}] {{ visibility: hidden !important; }}" if mark else None,
        )
        logger.info(f"Screenshot saved to {screenshot_path}")
        return screenshot_path

    async def _rendered_text(
        self, page: Page, url: str, html: str, mark: str = ""
    ) -> str:
        """Return the page's visible text, falling back to the captured HTML.

        The in-page script runs in the site's own JavaScript realm, so a page
        that mutates its DOM mid-run or overrides built-ins can make it throw
        (``NotFoundError`` from ``remove()``, ``TypeError`` from a patched
        prototype). The HTML is already captured by then and is what the text
        classifier reads, so losing the whole fetch to that is wrong; the
        archive path extracts text from HTML the same way.

        Args:
            page: The loaded Playwright page.
            url: URL being fetched, for logging.
            html: The page HTML already captured.
            mark: The attribute this fetch marked notices with; marked elements are
                left out. ``""`` leaves nothing out.

        Returns:
            str: The rendered text, or text extracted from ``html``.
        """
        try:
            return await page.evaluate(
                """(overlay) => {
                    // Remove script, style, and other non-content elements, and the
                    // notices _mark_overlays marked.
                    const elementsToRemove = document.querySelectorAll(
                        'script, style, noscript, iframe, object, embed, applet'
                        + (overlay ? ', [' + overlay + ']' : '')
                    );
                    elementsToRemove.forEach(el => el.remove());

                    // Get text content from body
                    const body = document.body;
                    if (!body) return '';

                    // Get text but preserve some structure
                    let textContent = body.innerText || body.textContent || '';

                    // Clean up excessive whitespace
                    textContent = textContent.replace(/\\n\\n\\n+/g, '\\n\\n');
                    textContent = textContent.trim();

                    return textContent;
                }""",
                mark,
            )
        except Exception as e:
            logger.warning(
                f"{for_log(url)}: in-page text extraction failed ({e}); "
                "extracting from the captured HTML",
                extra={"domain": domain_of(url), "stage": "fetch"},
            )
            from ..extract.text import TextProcessor

            # Body text only, like the in-page read: the word floor adds the title
            # and description itself, and must not count them twice.
            return TextProcessor.clean_and_normalize_text(
                TextProcessor.extract_text(html)
            )

    async def _mark_overlays(self, page: Page, url: str, mark: str) -> int:
        """Mark cookie and privacy notices drawn fixed over the page.

        For notices consent handling cannot answer, such as a bar whose only control
        is a close icon. See :data:`~.consent.MARK_OVERLAYS` for the rule. Nothing is
        removed here: the screenshot hides marked elements, text extraction drops
        them, and the saved HTML records what was dropped.

        Args:
            page: The loaded Playwright page.
            url: URL being fetched, for logging.
            mark: The attribute to mark with, from :func:`~.consent.new_mark`.

        Returns:
            int: How many elements were marked; 0 if the script failed.
        """
        try:
            return await page.evaluate(MARK_OVERLAYS, [mark, NOTICE_RE])
        except Exception as e:
            # Same hostile-realm risk as _rendered_text; an unmarked page is still a page.
            logger.warning(
                f"{for_log(url)}: could not mark overlays ({e})",
                extra={"domain": domain_of(url), "stage": "fetch"},
            )
            return 0

    async def _landed_disallowed(
        self, page: Page, url: str, result: FetchResult
    ) -> bool:
        """Whether the page ended up somewhere it must not be read; if so, say so.

        That is an address the guard refuses, or a page robots.txt disallows.

        Chromium follows a redirect by itself, so the rules asked before navigating
        were the first host's only: wunderland.com redirects to new.wunderland.com,
        whose robots.txt is ``Disallow: /``. The request to it has been made by now
        and cannot be taken back; what can be done is not to read and keep the page.

        Args:
            page: The page after navigation.
            url: The URL navigated to, already allowed.
            result: Marked ``robots_blocked`` when the landing page is disallowed.

        Returns:
            bool: True when the page must not be used.
        """
        landed = page.url
        if not landed.startswith(("http://", "https://")) or landed == url:
            return False
        # The redirect itself cannot be stopped (see netsafety), but what it led to
        # is not read, and its host is not sent a robots.txt request as well.
        refused = await self._address_check(landed)
        if refused is not None:
            _drop_page(result)
            result.error = f"redirected to {for_log(landed)}, a refused address"
            result.error_code = refused
            logger.warning(f"{for_log(url)}: {result.error}")
            return True
        if await self._robots_allow(landed):
            return False
        _drop_page(result)
        result.error = f"redirected to {for_log(landed)}, which robots.txt disallows"
        result.error_code = ErrorCode.ROBOTS_BLOCKED.value
        logger.info(f"{for_log(url)}: {result.error}")
        return True

    async def _extract_from_page(
        self,
        page: Page,
        url: str,
        screenshot_path: str | None = None,
        consent: ConsentHandler | None = None,
    ) -> FetchResult:
        """Extract all content from a loaded page.

        Args:
            page: The loaded Playwright page.
            url: URL being fetched, for logging.
            screenshot_path: Where to write the screenshot, if wanted.
            consent: The page's consent handler, from :meth:`_configure_page`.

        Returns:
            FetchResult: The extracted content.
        """
        result = FetchResult(url=url, success=False)

        try:
            timeout = self.config.playwright_timeout
            # `networkidle` loses whole sites: theverge, stackoverflow and
            # weather.com all time out on it (3 of 10 popular sites tested), and
            # outlook.com yields 1 usable token against 414 with this strategy.
            # Wait for the DOM, then race a short network-quiet window -- capped,
            # because nytimes.com does yield more text once the network settles,
            # so the upside is kept without the 20s cliff.
            # Both fetch_single and fetch_batch navigate here, so one throttle covers
            # both. max_parallel bounds one batch's pages in flight; this bounds
            # navigations across every fetcher in the process.
            await self._be_polite(url)
            async with self._politeness()[1].limit():
                response = await page.goto(
                    url, wait_until="domcontentloaded", timeout=timeout
                )
            if await self._landed_disallowed(page, url, result):
                return result
            # An error status is judged below whatever its content type: a JSON 503 is
            # the server failing, which the archive can answer, not a file.
            refused = (
                response
                and response.status < 400
                and response_refusal(response.headers, self.config)
            )
            if refused:
                code, result.error = refused
                result.error_code = code.value
                logger.warning(
                    f"{for_log(url)}: {result.error}",
                    extra={
                        "domain": domain_of(url),
                        "stage": "fetch",
                        "error_code": code.value,
                    },
                )
                return result
            settle = self.config.settle_ms
            quiet = self.config.network_quiet_ms
            await page.wait_for_timeout(settle)
            # A chatty page never going quiet is fine -- we already have the DOM.
            # Playwright reads a timeout of 0 as "wait forever", so 0 skips the wait.
            if quiet:
                with contextlib.suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=quiet)
            if consent is not None:
                await consent.settle(page, self.config.consent_timeout_ms)

            # Content-Length can be absent or false, so measure what actually loaded,
            # cheaply in the page first. The navigation timeout already
            # bounds how long a download can run.
            limit = self.config.max_page_bytes
            size = await page.evaluate(
                "() => (document.documentElement?.outerHTML.length ?? 0)"
            )
            if size > limit:
                result.error = (
                    f"page is {size:,} characters, over the {limit:,}-byte limit"
                )
                result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
                logger.warning(f"{for_log(url)}: {result.error}")
                return result

            # Extract HTML. A site that redirects after DOMContentLoaded (e.g.
            # outlook.com -> login) can be mid-navigation here, and page.content()
            # raises "Unable to retrieve content because the page is navigating".
            # `networkidle` used to mask this by waiting for the redirect to
            # finish; wait explicitly instead of going back to it.
            # Marked after consent handling, so only what it left behind is marked.
            mark = new_mark() if self.config.dismiss_consent else ""
            if mark:
                await self._mark_overlays(page, url, mark)
            result.html = adopt_marks(
                await self._content_after_navigation(page, timeout), mark
            )
            # Asked where the HTML was read, and again after the last read: a script
            # can navigate, and back, at any point.
            if await self._landed_disallowed(page, url, result):
                return result
            # The in-page measurement above runs in the page's own world, which its
            # scripts can fake or outgrow; this one they cannot. Checked before the
            # HTML is parsed or cached.
            if len(result.html.encode("utf-8", errors="replace")) > limit:
                result.error = f"page HTML is over the {limit:,}-byte limit"
                result.error_code = ErrorCode.CONTENT_TOO_LARGE.value
                result.html = ""
                logger.warning(f"{for_log(url)}: {result.error}")
                return result

            status = response.status if response else None
            blocked = detect_block(result.html, status=status, domain=domain_of(url))
            if blocked:
                result.success = False
                result.error = blocked.reason
                result.error_code = ErrorCode.BOT_BLOCKED.value
                logger.warning(
                    f"{for_log(url)}: {blocked.reason}",
                    extra={
                        "domain": domain_of(url),
                        "stage": "fetch",
                        "error_code": "bot_blocked",
                        "vendor": blocked.vendor,
                    },
                )
                return result

            # Any other error status is the server's own error page -- a 503
            # maintenance notice, a 404 -- not the site. Reported, it reaches
            # the archive fallback instead of the model.
            if status is not None and status >= 400:
                result.error = f"HTTP {status} from {for_log(url)}"
                result.error_code = ErrorCode.HTTP_ERROR.value
                result.html = ""
                logger.warning(
                    f"{for_log(url)}: {result.error}",
                    extra={
                        "domain": domain_of(url),
                        "stage": "fetch",
                        "error_code": ErrorCode.HTTP_ERROR.value,
                    },
                )
                return result

            # Extract metadata
            result.title = await page.title()

            # Get meta description
            meta_desc = await page.query_selector('meta[name="description"]')
            if meta_desc:
                desc_content = await meta_desc.get_attribute("content")
                result.meta_description = desc_content or ""

            # Also try og:description if regular description is empty
            if not result.meta_description:
                og_desc = await page.query_selector('meta[property="og:description"]')
                if og_desc:
                    og_content = await og_desc.get_attribute("content")
                    result.meta_description = og_content or ""

            # Screenshot before the text read: that script deletes the page's <style>
            # elements, so a screenshot taken after it was of an unstyled page.
            # The two succeed independently. A screenshot that times out on a
            # web font must not throw away text that loaded, which is all a text
            # classification needs; the image path reports the missing screenshot.
            try:
                result.screenshot_path = await self._capture_screenshot(
                    page, screenshot_path, mark
                )
            except Exception as e:
                from ..outcomes import classify_exception

                result.screenshot_path = ""
                logger.warning(
                    f"Screenshot failed for {for_log(url)}, keeping the text: {e}",
                    extra={
                        "domain": domain_of(url),
                        "stage": "fetch",
                        "error_code": classify_exception(e).value,
                    },
                )
            result.text = await self._rendered_text(page, url, result.html, mark)
            if await self._landed_disallowed(page, url, result):
                return result

            # A page whose entire rendered body is a handful of words did not
            # load as text; caching that makes the failure permanent, which is
            # how spotify.com came to sit in the cache with 8 usable tokens
            # against 292 on a live refetch.
            #
            # It is still a page, though, and it renders. Screenshot-only
            # classification exists precisely for callers with no text -- bot
            # walls, image-only landing pages, JS-heavy sites -- so failing the
            # whole fetch here made the image path useless on exactly the pages
            # it is for. `espn.com` renders 11 words and a complete homepage.
            #
            # So keep the screenshot, and drop the text and HTML rather than the
            # result. The collector writes HTML only when
            # `result.html` is non-empty, so nothing thin is cached either way,
            # and the text classifier applies this same floor again before
            # scoring.
            # Counted as the classifier counts: the title and description lead the
            # model text, so a short page with a title can still clear the floor.
            from ..extract.text import page_head

            floor = self.config.min_tokens
            counted = f"{page_head(result.html)} {result.text}"
            thin = is_thin(counted, min_tokens=floor)
            if thin:
                words = len(counted.split())
                result.error = (
                    f"page rendered only {words} words, below the {floor}-word floor"
                )
                result.error_code = ErrorCode.THIN_CONTENT.value
                result.success = bool(result.screenshot_path)
                result.html = ""
                result.text = ""
                logger.warning(
                    f"{for_log(url)}: {result.error}"
                    + (
                        "; keeping the screenshot for image classification"
                        if result.success
                        else ""
                    ),
                    extra={
                        "domain": domain_of(url),
                        "stage": "fetch",
                        "error_code": ErrorCode.THIN_CONTENT.value,
                    },
                )
                return result

            result.success = True
            logger.info(
                f"Successfully extracted content from {for_log(url)} "
                f"(HTML: {len(result.html)} chars, Text: {len(result.text)} chars)"
            )

        except Exception as e:
            # Name it. Without this a Playwright navigation timeout reaches the
            # caller as `unknown`, which hides the single most common fetch
            # failure and stops the archive fallback from even being tried.
            from ..outcomes import classify_exception

            result.error = str(e)
            result.error_code = classify_exception(e).value
            logger.error(
                f"Failed to extract content from {for_log(url)}: {e}",
                extra={
                    "domain": domain_of(url),
                    "stage": "fetch",
                    "error_code": result.error_code,
                },
            )

        return result

    async def fetch_single(
        self, url: str, screenshot_path: str | None = None
    ) -> FetchResult:
        """Fetch content from a single URL."""
        url = page_url(url)

        # Cheapest and most-refusing first, and nothing reaches the host before
        # robots.txt has allowed it: the address check only resolves, the URL check
        # touches nothing, and robots.txt is the one request a disallowed host still
        # expects. What the page turns out to be is checked from the browser's own
        # response (content_validation.response_refusal), not by asking first.
        bad = await self._address_check(url)
        if bad is not None:
            refused = FetchResult(
                url=url, success=False, error=f"refused address: {bad}", error_code=bad
            )
            # A name that does not resolve today (a lapsed domain, a DNS outage) may
            # still be on archive.org, which is what the fallback is for. Refusals of
            # private addresses are final.
            if bad == ErrorCode.DNS_ERROR.value:
                return await self._fallback(refused, screenshot_path)
            return refused

        why = url_refusal(url, self.config)
        if why:
            return FetchResult(
                url=url,
                success=False,
                error=why,
                error_code=ErrorCode.CONTENT_TYPE_REJECTED.value,
            )

        if not await self._robots_allow(url):
            return await self._fallback(
                FetchResult(
                    url=url,
                    success=False,
                    error="disallowed by robots.txt",
                    error_code=ErrorCode.ROBOTS_BLOCKED.value,
                )
            )

        try:
            result = await self._load(url, screenshot_path)
        except BrowserLaunchError as exc:
            return _not_loaded(url, exc)

        # Outside the browser block on purpose: the fallback launches its own
        # browser for the archived screenshot, and nesting them is needless.
        return await self._fallback(result, screenshot_path)

    async def _load(self, url: str, screenshot_path: str | None) -> FetchResult:
        """Load one page in a browser of its own.

        Args:
            url: The page, already checked and allowed.
            screenshot_path: Where its screenshot goes, if one is wanted.

        Returns:
            FetchResult: What the page gave.
        """
        async with async_playwright() as p:
            browser = await self._launch(p)

            context = await browser.new_context(
                **self._proxy_kwargs(),
                **self._context_kwargs(),
                ignore_https_errors=False,
            )

            page = await context.new_page()

            consent = await self._configure_page(page, url)
            result = await self._extract_from_page(page, url, screenshot_path, consent)
            _log_consent(consent)

            await context.close()
            await browser.close()
        return result

    async def fetch_batch(
        self, urls: list[str], screenshot_paths: list[str]
    ) -> list[FetchResult]:
        """Fetch multiple URLs in parallel.

        Args:
            urls: URLs or bare domains to fetch.
            screenshot_paths: Where each URL's screenshot goes, aligned with ``urls``.

        Returns:
            list[FetchResult]: One result per URL, in input order.
        """
        # One slot per input, filled by position: refusals and fetches finish in
        # different orders, and two spellings of one page share a URL, so neither the
        # order of completion nor the URL can say which input a result belongs to.
        slots: list[FetchResult | None] = [None] * len(urls)
        to_fetch: list[tuple[int, str, str]] = []
        # Names that did not resolve, and pages robots.txt keeps us from, go to the
        # fallbacks with the failed fetches.
        unresolved: list[tuple[int, FetchResult, str]] = []

        for index, (url, shot) in enumerate(zip(urls, screenshot_paths, strict=True)):
            normalized_url = page_url(url)

            bad = await self._address_check(normalized_url)
            if bad is not None:
                refused = FetchResult(
                    url=normalized_url,
                    success=False,
                    error=f"refused address: {bad}",
                    error_code=bad,
                )
                slots[index] = refused
                if bad == ErrorCode.DNS_ERROR.value:
                    unresolved.append((index, refused, shot))
                continue

            why = url_refusal(normalized_url, self.config)
            if why:
                logger.warning(f"Skipping {for_log(normalized_url)}: {why}")
                slots[index] = FetchResult(
                    url=normalized_url,
                    success=False,
                    error=why,
                    error_code=ErrorCode.CONTENT_TYPE_REJECTED.value,
                )
                continue

            if not await self._robots_allow(normalized_url):
                refused = FetchResult(
                    url=normalized_url,
                    success=False,
                    error="disallowed by robots.txt",
                    error_code=ErrorCode.ROBOTS_BLOCKED.value,
                )
                slots[index] = refused
                unresolved.append((index, refused, shot))
                continue

            to_fetch.append((index, normalized_url, shot))

        if not to_fetch:
            await self._recover_into(slots, unresolved)
            return [r for r in slots if r is not None]

        logger.info(
            f"Starting batch fetch for {len(to_fetch)} URLs "
            f"with {self.max_parallel} parallel workers"
        )

        try:
            fetched = await self._load_all(to_fetch)
        except BrowserLaunchError as exc:
            # The other inputs keep their own verdicts, and the caller its cached pages.
            # Not the archive's to answer: the launch failed, not the sites.
            logger.error(f"No page can be loaded: {exc}")
            for index, url, _ in to_fetch:
                slots[index] = _not_loaded(url, exc)
            await self._recover_into(slots, unresolved)
        else:
            loaded = [
                (index, result, shot)
                for (index, _, shot), result in zip(to_fetch, fetched, strict=True)
            ]
            await self._recover_into(slots, loaded + unresolved)
        results = [r for r in slots if r is not None]

        logger.info(
            f"Batch fetch complete. Success: {sum(r.success for r in results)}/{len(results)}"
        )
        return results

    async def _load_all(
        self, to_fetch: list[tuple[int, str, str]]
    ) -> list[FetchResult]:
        """Load a batch of pages in one browser, ``max_parallel`` at a time.

        Args:
            to_fetch: ``(slot index, url, screenshot path)`` for each page, already
                checked and allowed.

        Returns:
            list[FetchResult]: One result per page, in order.
        """
        async with async_playwright() as p:
            browser = await self._launch(p)

            # max_parallel workers, each with its own context, each loading one page
            # at a time: so max_parallel is the number of pages in flight, and a
            # batch of 500 holds 500 pages open at no point.
            contexts = [
                await browser.new_context(
                    **self._proxy_kwargs(),
                    **self._context_kwargs(),
                    ignore_https_errors=False,
                )
                for _ in range(min(self.max_parallel, len(to_fetch)))
            ]
            fetched: list[FetchResult] = [
                FetchResult(url=url, success=False) for _, url, _ in to_fetch
            ]
            pending = iter(enumerate(to_fetch))

            async def work(context) -> None:
                # One shared iterator: next() runs between awaits, so no two
                # workers take the same URL.
                for i, (_, url, screenshot_path) in pending:
                    # Nothing one page does, opening and closing included, may end the
                    # worker: the rest of the batch would be lost with it.
                    page = None
                    try:
                        page = await context.new_page()
                        consent = await self._configure_page(page, url)
                        fetched[i] = await self._extract_from_page(
                            page, url, screenshot_path, consent
                        )
                        _log_consent(consent)
                    except Exception as exc:
                        logger.error(f"Task failed for {for_log(url)}: {exc}")
                        fetched[i] = FetchResult(url=url, success=False, error=str(exc))
                    finally:
                        if page is not None:
                            with contextlib.suppress(Exception):
                                await page.close()

            logger.info(f"Fetching {len(to_fetch)} URLs on {len(contexts)} workers")
            await asyncio.gather(*(work(c) for c in contexts))

            # Cleanup
            logger.debug("Cleaning up browser contexts")
            for closable in (*contexts, browser):
                with contextlib.suppress(Exception):
                    await closable.close()
        return fetched

    async def _recover_into(
        self, slots: list[FetchResult | None], items: list[tuple[int, FetchResult, str]]
    ) -> None:
        """Run the archive fallback over batch results and put them in their slots.

        Args:
            slots: One result slot per input, filled in place.
            items: ``(slot index, result, screenshot path)`` for each result.
        """
        recovered = await self._recover_batch(
            [result for _, result, _ in items], [shot for *_, shot in items]
        )
        for (index, _, _), result in zip(items, recovered, strict=True):
            slots[index] = result

    async def _recover_batch(
        self, fetched: list[FetchResult], screenshot_paths: list[str]
    ) -> list[FetchResult]:
        """Give each batch failure one try at archive.org, then Common Crawl.

        Runs after the live browser is down, on the same verdicts
        :meth:`fetch_single` falls back on. Serialized: both are shared services that
        ask clients not to send requests in parallel.

        When archive.org refuses or rate-limits, the batch pauses (60 seconds,
        doubling) and asks about the same domain again. Only an unbroken stretch counts
        against ``archive_unavailable_wait``: archive.org that answers between
        refusals is pacing the batch, not down. Past that, archive.org is skipped for
        the rest of the batch, because it would only refuse those too. Common Crawl is
        still asked for every failure; it paces and pauses itself
        (:mod:`piedomains.fetch.commoncrawl`). Domains neither recovers keep their
        verdict, which says whether to retry them.

        Args:
            fetched: Live results, in the order of ``screenshot_paths``.
            screenshot_paths: Where each domain's screenshot goes.

        Returns:
            list[FetchResult]: ``fetched``, with recoverable failures replaced by the
            first usable copy.
        """
        unavailable = {
            ErrorCode.ARCHIVE_RATE_LIMITED.value,
            ErrorCode.CONNECTION_ERROR.value,
        }
        budget = self.config.archive_unavailable_wait
        waited, pause = 0.0, _ARCHIVE_FIRST_PAUSE
        archive_on = True
        for i, result in enumerate(fetched):
            live_code = result.error_code
            if archive_on and live_code in _ARCHIVE_RECOVERABLE:
                while True:
                    started = time.monotonic()
                    # A copy, because the fallback writes the archive's error onto it.
                    answer = await self._archive_fallback(
                        replace(result), screenshot_paths[i]
                    )
                    if answer.archive_error_code not in unavailable:
                        waited, pause = 0.0, _ARCHIVE_FIRST_PAUSE
                        break
                    # The stretch counts the time spent asking as well as the pauses.
                    waited += time.monotonic() - started
                    if waited >= budget:
                        archive_on = False
                        logger.warning(
                            f"archive.org is still unavailable after {waited:.0f}s; "
                            f"skipping the archive fallback for the rest of this batch",
                            extra={"stage": "fetch", "source": "archive"},
                        )
                        break
                    # The last pause is cut to what is left, so the batch waits the
                    # whole budget rather than giving up a pause early.
                    nap = min(pause, budget - waited)
                    logger.info(
                        f"archive.org is unavailable; pausing {nap:.0f}s",
                        extra={"stage": "fetch", "source": "archive"},
                    )
                    await asyncio.sleep(nap)
                    waited += nap
                    pause *= 2
                result = answer
            fetched[i] = await self._commoncrawl_fallback(result, live_code)
        return fetched
