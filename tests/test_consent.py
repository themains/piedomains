"""Cookie and consent pop-ups are answered before a live page is read.

spiegel.de and lemonde.fr put the whole page behind a consent wall, and a banner's
text can become the page's text. The fetcher runs DuckDuckGo's autoconsent, set to
reject, and waits for a pop-up it found to be answered.
"""

import asyncio
import gzip
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from piedomains.config import get_config
from piedomains.extract.text import TextProcessor
from piedomains.fetch import PlaywrightFetcher
from piedomains.fetch.consent import VENDOR, ConsentHandler, autoconsent_version

from .conftest import skip_if_no_browser

ARTICLE = "".join(
    f"<p>Harbor council meeting {i} approved the new ferry schedule and the "
    "pier repairs after a long public debate about fares and parking.</p>"
    for i in range(12)
)

# A banner no rule names: no consent-manager script, generated class names. Only
# autoconsent's heuristic can find it, by its wording and its buttons. Rejecting
# removes it and records the choice in the page, so the test sees which button won.
BANNER = """
<div id="b" class="x1q2" role="dialog" aria-label="Cookie consent"
     style="position:fixed;bottom:0;left:0;right:0;padding:24px;background:#fff;z-index:99">
  <p>We use cookies and similar technologies to personalize content and ads and to
  analyze our traffic. You can accept all cookies or reject non-essential cookies.</p>
  <button id="accept" onclick="choose('accepted')">Accept all</button>
  <button id="reject" onclick="choose('rejected')">Reject all</button>
</div>
<script>
  function choose(c) {
    document.getElementById('b').remove();
    const m = document.createElement('meta');
    m.name = 'consent-choice'; m.content = c;
    document.head.appendChild(m);
  }
</script>
"""

PAGE = (
    "<!DOCTYPE html><html><head><title>Harbor News</title></head><body>"
    f"<main><h1>Harbor News</h1>{ARTICLE}</main>{BANNER}</body></html>"
)


def _fetch(html: str, **settings):
    """Load ``html`` as https://x.test/ through the fetcher's own page setup."""
    from playwright.async_api import async_playwright

    async def go():
        async with async_playwright() as p:
            browser = await p.chromium.launch()
            try:
                tab = await browser.new_page()
                fetcher = PlaywrightFetcher()
                fetcher.config = get_config().model_copy(update=settings)
                # x.test does not resolve, so the address guard would abort it; and
                # politeness asks the real host for robots.txt.
                with (
                    patch.object(
                        fetcher, "_address_check", AsyncMock(return_value=None)
                    ),
                    patch.object(fetcher, "_be_polite", AsyncMock()),
                ):
                    consent = await fetcher._configure_page(tab, "https://x.test/")
                    # Registered after the fetcher's own route, so it answers first.
                    await tab.route(
                        "https://x.test/**",
                        lambda route: route.fulfill(
                            body=html, content_type="text/html"
                        ),
                    )
                    result = await fetcher._extract_from_page(
                        tab, "https://x.test/", None, consent
                    )
                return result, consent
            finally:
                await browser.close()

    return asyncio.run(go())


@skip_if_no_browser()
def test_an_unknown_banner_is_rejected_and_leaves_the_text():
    result, consent = _fetch(PAGE)
    assert consent is not None
    assert result.success, result.error
    assert 'content="rejected"' in result.html, consent.events
    text = TextProcessor.process_html_to_text(result.html)
    assert "we use cookies" not in text.lower()
    assert "ferry schedule" in text.lower()


@skip_if_no_browser()
def test_switched_off_the_banner_stays():
    result, consent = _fetch(PAGE, dismiss_consent=False)
    assert consent is None
    assert result.success, result.error
    assert 'content="rejected"' not in result.html
    assert "we use cookies" in result.html.lower()


def test_page_without_a_pop_up_waits_nothing():
    page = SimpleNamespace(wait_for_timeout=AsyncMock())
    handler = ConsentHandler("https://x.test/")
    handler.states = {"main": "nothingDetected", "ad-frame": "started"}
    asyncio.run(handler.settle(page, timeout_ms=5000))  # pyright: ignore[reportArgumentType]
    page.wait_for_timeout.assert_not_awaited()


def test_wait_for_an_answer_is_capped():
    async def sleep(ms):
        await asyncio.sleep(ms / 1000)

    page = SimpleNamespace(wait_for_timeout=AsyncMock(side_effect=sleep))
    handler = ConsentHandler("https://x.test/")
    handler.states = {"main": "runningOptOut"}  # never finishes

    async def timed():
        start = asyncio.get_running_loop().time()
        await handler.settle(page, timeout_ms=300)  # pyright: ignore[reportArgumentType]
        return asyncio.get_running_loop().time() - start

    assert asyncio.run(timed()) < 0.4


def test_the_timeout_caps_the_whole_wait_including_the_pause():
    """10 ms means 10 ms: no 200 ms poll step, no 500 ms pause after giving up."""

    async def sleep(ms):
        await asyncio.sleep(ms / 1000)

    page = SimpleNamespace(wait_for_timeout=AsyncMock(side_effect=sleep))
    handler = ConsentHandler("https://x.test/")
    handler.states = {"main": "runningOptOut"}

    async def timed():
        start = asyncio.get_running_loop().time()
        await handler.settle(page, timeout_ms=10)  # pyright: ignore[reportArgumentType]
        return asyncio.get_running_loop().time() - start

    assert asyncio.run(timed()) < 0.1


def test_a_malformed_outcome_message_cannot_break_logging():
    """The page can call the binding, so a message may lack any field."""
    handler = ConsentHandler("https://x.test/")
    frame = AsyncMock()
    for message in ({"type": "popupFound"}, {"type": "optOutResult"}):
        asyncio.run(handler._on_message({"frame": frame}, message))
    handler.log()
    assert handler.summary() == "unknown: opt-out failed"


def test_each_consent_manager_reports_its_own_outcome():
    handler = ConsentHandler("https://x.test/")
    frame = AsyncMock()
    for message in (
        {"type": "popupFound", "cmp": "A"},
        {"type": "optOutResult", "cmp": "A", "result": False},
        {"type": "popupFound", "cmp": "B"},
        {"type": "optOutResult", "cmp": "B", "result": True},
        {"type": "popupFound", "cmp": "C"},
    ):
        asyncio.run(handler._on_message({"frame": frame}, message))
    assert handler.summary() == (
        "A: opt-out failed; B: opted out; C: found, not answered"
    )


def test_replies_go_to_the_frame_that_asked():
    """Sourcepoint runs in an iframe; an answer sent to the top page never reaches it."""
    top, iframe = AsyncMock(), AsyncMock()
    handler = ConsentHandler("https://x.test/")
    asyncio.run(handler._on_message({"frame": iframe}, {"type": "init"}))
    iframe.evaluate.assert_awaited_once()
    top.evaluate.assert_not_awaited()
    sent = iframe.evaluate.await_args.args
    assert sent[1]["autoAction"] == "optOut"


def test_eval_requests_run_in_the_asking_frame_and_answer_a_boolean():
    frame = AsyncMock()
    frame.evaluate.side_effect = [1, None]
    handler = ConsentHandler("https://x.test/")
    asyncio.run(
        handler._on_message(
            {"frame": frame}, {"type": "eval", "id": "7", "code": "() => 1"}
        )
    )
    first, second = frame.evaluate.await_args_list
    assert first.args == ("() => 1",)
    assert second.args[1] == {"type": "evalResp", "id": "7", "result": True}


def test_messages_that_are_not_objects_are_ignored():
    frame = AsyncMock()
    handler = ConsentHandler("https://x.test/")
    asyncio.run(handler._on_message({"frame": frame}, "init"))
    frame.evaluate.assert_not_awaited()


def test_switched_off_no_handler_is_attached():
    page = AsyncMock()
    fetcher = PlaywrightFetcher()
    fetcher.config = get_config().model_copy(update={"dismiss_consent": False})
    assert asyncio.run(fetcher._configure_page(page, "https://x.test/")) is None
    page.expose_binding.assert_not_awaited()


def test_vendored_copy_is_complete_and_traceable():
    source = json.loads((VENDOR / "source.json").read_text())
    assert source["version"] == autoconsent_version()
    assert source["integrity"].startswith("sha512-")
    assert source["license"] == "MPL-2.0"
    assert "Mozilla Public License" in (VENDOR / "LICENSE").read_text()
    rules = json.loads(gzip.decompress((VENDOR / "compact-rules.json.gz").read_bytes()))
    assert len(rules["r"]) > 1000


def test_a_logging_failure_does_not_erase_a_fetched_page():
    """Diagnostics run after the page is read; they must not turn it into a failure."""
    from piedomains.fetch.live import _log_consent

    handler = ConsentHandler("https://x.test/")
    with patch.object(handler, "log", side_effect=RuntimeError("boom")):
        _log_consent(handler)  # must not raise
    _log_consent(None)
