#!/usr/bin/env python

"""Offline tests for recovering unfetchable pages from archive.org.

Six of the 44 domains in `tests/eval/labels.csv` serve an anti-bot interstitial
instead of content, and no amount of header tuning gets past them -- DataDome
and Cloudflare fingerprint headless Chromium itself. archive.org already holds
those pages, so the fallback fetches them there instead of evading anyone.

Two properties matter enough to pin down here:

* a capture from years ago is *not* a stand-in for the live page, and
* archive.org being rate-limited says nothing about the domain, so it must not
  harden into a terminal `cannot_classify` the caller cannot act on.
"""

import asyncio
import threading
import unittest
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from wayback.exceptions import WaybackRetryError

from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher
from piedomains.outcomes import RETRYABLE, ErrorCode


def record(ts: datetime, url="https://etsy.com/"):
    """Build a stand-in CdxRecord.

    Args:
        ts: Capture timestamp.
        url: Original URL the capture is of.

    Returns:
        SimpleNamespace: An object shaped like a ``CdxRecord``.
    """
    return SimpleNamespace(
        timestamp=ts, original=url, status_code=200, mimetype="text/html"
    )


def blocked(domain="etsy.com") -> FetchResult:
    """Build the FetchResult a detected bot wall produces.

    Args:
        domain: Domain that was blocked.

    Returns:
        FetchResult: A failed, bot-blocked result.
    """
    return FetchResult(
        url=f"https://{domain}/",
        success=False,
        error="datadome challenge page served instead of content",
        error_code=ErrorCode.BOT_BLOCKED.value,
    )


def run(coro):
    """Run a coroutine to completion.

    Args:
        coro: The coroutine to run.

    Returns:
        Any: Whatever the coroutine returned.
    """
    return asyncio.run(coro)


class TestFallbackTriggers(unittest.TestCase):
    """Which live-fetch verdicts the archive is asked to answer."""

    def test_success_is_left_alone(self):
        ok = FetchResult(url="https://cnn.com/", success=True, text="real content")
        out = run(PlaywrightFetcher()._archive_fallback(ok))
        self.assertIs(out, ok)
        self.assertEqual(out.source, "live")

    def test_thin_content_does_not_trigger_it(self):
        """A page that loaded but said little is not an acquisition failure."""
        thin = FetchResult(
            url="https://x.com/",
            success=False,
            error_code=ErrorCode.THIN_CONTENT.value,
        )
        with patch.object(ArchiveFetcher, "fetch_single") as archive:
            out = run(PlaywrightFetcher()._archive_fallback(thin))
        archive.assert_not_called()
        self.assertIs(out, thin)

    def test_timeout_triggers_it(self):
        """monster.com timed out rather than being walled; same missing page."""
        timed_out = FetchResult(
            url="https://monster.com/",
            success=False,
            error_code=ErrorCode.TIMEOUT.value,
        )
        recovered = FetchResult(
            url="https://web.archive.org/...",
            success=True,
            text="jobs hiring employers resume",
            snapshot_timestamp="20260726153506",
            source="archive",
        )
        with patch.object(ArchiveFetcher, "fetch_single", return_value=recovered):
            out = run(PlaywrightFetcher()._archive_fallback(timed_out))
        self.assertTrue(out.success)
        self.assertEqual(out.source, "archive")

    def test_tls_error_triggers_it(self):
        """A broken certificate is read from the archive, not by skipping verification."""
        bad_cert = FetchResult(
            url="https://cert.test.org/",
            success=False,
            error_code=ErrorCode.TLS_ERROR.value,
        )
        recovered = FetchResult(
            url="https://web.archive.org/...",
            success=True,
            text="hosting domains email",
            snapshot_timestamp="20260726153506",
            source="archive",
        )
        with patch.object(
            ArchiveFetcher, "fetch_single", return_value=recovered
        ) as archive:
            out = run(PlaywrightFetcher()._archive_fallback(bad_cert))
        archive.assert_called_once()
        self.assertTrue(out.success)
        self.assertEqual(out.source, "archive")

    def test_batch_falls_back_on_the_same_verdicts_as_single(self):
        """A batch used to send only bot walls to the archive."""
        codes = [
            ErrorCode.TLS_ERROR.value,
            ErrorCode.TIMEOUT.value,
            ErrorCode.THIN_CONTENT.value,
        ]
        fetched = [
            FetchResult(url=f"https://test.org/{i}", success=False, error_code=c)
            for i, c in enumerate(codes)
        ]
        recovered = FetchResult(
            url="https://web.archive.org/...",
            success=True,
            text="archived text",
            snapshot_timestamp="20260726153506",
            source="archive",
        )
        with patch.object(
            ArchiveFetcher, "fetch_single", return_value=recovered
        ) as archive:
            out = run(PlaywrightFetcher()._recover_batch(fetched, ["a", "b", "c"]))
        self.assertEqual(archive.call_count, 2)
        self.assertEqual([r.source for r in out], ["archive", "archive", "live"])

    def _batch(self, n):
        return [
            FetchResult(
                url=f"https://test.org/{i}",
                success=False,
                error="live timeout",
                error_code=ErrorCode.TIMEOUT.value,
            )
            for i in range(n)
        ]

    def _unavailable(self, code):
        return FetchResult(
            url="https://web.archive.org/...",
            success=False,
            error="archive.org unreachable",
            error_code=code,
            source="archive",
        )

    def _recovered(self):
        return FetchResult(
            url="https://web.archive.org/...",
            success=True,
            text="archived text",
            snapshot_timestamp="20260726153506",
            source="archive",
        )

    def test_batch_waits_out_archive_refusals_and_retries_the_same_domain(self):
        # archive.org refuses connections in stretches of about a minute. Moving on
        # to the next domain lost every domain in the stretch.
        for code in (ErrorCode.CONNECTION_ERROR, ErrorCode.ARCHIVE_RATE_LIMITED):
            with self.subTest(code=code.value):
                answers = [
                    self._unavailable(code.value),
                    self._recovered(),
                    self._recovered(),
                ]
                with (
                    patch.object(ArchiveFetcher, "fetch_single", side_effect=answers),
                    patch("piedomains.fetch.live.asyncio.sleep") as sleep,
                ):
                    out = run(
                        PlaywrightFetcher()._recover_batch(self._batch(2), ["p"] * 2)
                    )
                self.assertEqual([r.source for r in out], ["archive", "archive"])
                self.assertEqual([c.args[0] for c in sleep.call_args_list], [60])

    def test_batch_gives_up_when_archive_stays_unavailable(self):
        fetcher = PlaywrightFetcher()
        down = self._unavailable(ErrorCode.CONNECTION_ERROR.value)
        with (
            patch.object(fetcher.config, "archive_unavailable_wait", 300),
            patch.object(ArchiveFetcher, "fetch_single", return_value=down) as archive,
            patch("piedomains.fetch.live.asyncio.sleep") as sleep,
        ):
            out = run(fetcher._recover_batch(self._batch(4), ["p"] * 4))
        # 60 + 120, then the last pause is cut to the ~120 seconds left: the batch
        # waits the whole budget, and asks once more at its end.
        naps = [c.args[0] for c in sleep.call_args_list]
        self.assertEqual(naps[:2], [60, 120])
        self.assertAlmostEqual(sum(naps), 300, delta=1)
        self.assertEqual(archive.call_count, 4)
        # Every domain keeps its retryable live verdict, and retries do not pile up
        # copies of the archive's error.
        self.assertEqual({r.error_code for r in out}, {ErrorCode.TIMEOUT.value})
        self.assertEqual(out[0].error.count("archive.org unreachable"), 1)
        self.assertEqual(out[1].error, "live timeout")

    def test_refusals_between_answers_do_not_use_up_the_wait(self):
        # archive.org that answers between refusals is pacing the batch, not down.
        fetcher = PlaywrightFetcher()
        down = self._unavailable(ErrorCode.CONNECTION_ERROR.value)
        answers = [down, self._recovered()] * 5
        with (
            patch.object(fetcher.config, "archive_unavailable_wait", 100),
            patch.object(ArchiveFetcher, "fetch_single", side_effect=answers),
            patch("piedomains.fetch.live.asyncio.sleep") as sleep,
        ):
            out = run(fetcher._recover_batch(self._batch(5), ["p"] * 5))
        self.assertEqual({r.source for r in out}, {"archive"})
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [60] * 5)

    def test_no_wait_budget_stops_at_the_first_refusal(self):
        fetcher = PlaywrightFetcher()
        down = self._unavailable(ErrorCode.ARCHIVE_RATE_LIMITED.value)
        with (
            patch.object(fetcher.config, "archive_unavailable_wait", 0),
            patch.object(ArchiveFetcher, "fetch_single", return_value=down) as archive,
            patch("piedomains.fetch.live.asyncio.sleep") as sleep,
        ):
            out = run(fetcher._recover_batch(self._batch(4), ["p"] * 4))
        archive.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual({r.error_code for r in out}, {ErrorCode.TIMEOUT.value})

    def test_disabled_by_config(self):
        fetcher = PlaywrightFetcher()
        with (
            patch.object(fetcher.config, "archive_fallback", False),
            patch.object(ArchiveFetcher, "fetch_single") as archive,
        ):
            out = run(fetcher._archive_fallback(blocked()))
        archive.assert_not_called()
        self.assertEqual(out.error_code, ErrorCode.BOT_BLOCKED.value)


class TestRecovery(unittest.TestCase):
    """What a successful recovery looks like to the caller."""

    def test_recovered_row_is_marked_as_archived(self):
        recovered = FetchResult(
            url="https://web.archive.org/web/20260727020309id_/https://etsy.com/",
            success=True,
            text="handmade vintage shop sellers",
            snapshot_timestamp="20260727020309",
            source="archive",
        )
        with patch.object(ArchiveFetcher, "fetch_single", return_value=recovered):
            out = run(PlaywrightFetcher()._archive_fallback(blocked()))

        self.assertTrue(out.success)
        self.assertEqual(out.source, "archive")
        self.assertEqual(out.snapshot_timestamp, "20260727020309")
        # Keyed on what was asked for, not the playback URL, or the cache key
        # and the result row would disagree about which domain this is.
        self.assertEqual(out.url, "https://etsy.com/")

    def test_fallback_exception_leaves_the_block_verdict(self):
        with patch.object(
            ArchiveFetcher, "fetch_single", side_effect=RuntimeError("boom")
        ):
            out = run(PlaywrightFetcher()._archive_fallback(blocked()))
        self.assertFalse(out.success)
        self.assertEqual(out.error_code, ErrorCode.BOT_BLOCKED.value)


class TestTerminalVersusRetryable(unittest.TestCase):
    """Only a definitive "the archive lacks this" is allowed to be terminal."""

    def test_no_snapshot_becomes_cannot_classify(self):
        empty = FetchResult(
            url="https://sciencemag.org/",
            success=False,
            error="no 200 capture near 20260726",
            error_code=ErrorCode.NO_ARCHIVE_SNAPSHOT.value,
        )
        with patch.object(ArchiveFetcher, "fetch_single", return_value=empty):
            out = run(PlaywrightFetcher()._archive_fallback(blocked("sciencemag.org")))
        self.assertEqual(out.error_code, ErrorCode.CANNOT_CLASSIFY.value)
        self.assertIn("no 200 capture", out.error)

    def test_rate_limiting_stays_retryable(self):
        """archive.org throttling us says nothing about the domain."""
        throttled = FetchResult(
            url="https://etsy.com/",
            success=False,
            error="archive.org rate limited",
            error_code=ErrorCode.ARCHIVE_RATE_LIMITED.value,
        )
        with patch.object(ArchiveFetcher, "fetch_single", return_value=throttled):
            out = run(PlaywrightFetcher()._archive_fallback(blocked()))
        self.assertEqual(out.error_code, ErrorCode.BOT_BLOCKED.value)
        self.assertIn(ErrorCode(out.error_code), RETRYABLE)


class TestArchiveUnreachable(unittest.TestCase):
    """archive.org not answering is not archive.org saying it has nothing."""

    def _unreachable(self):
        from requests.exceptions import ReadTimeout
        from wayback.exceptions import WaybackRetryError

        return patch.object(
            ArchiveFetcher,
            "_fetch_html",
            side_effect=WaybackRetryError(3, 10, ReadTimeout("archive read timed out")),
        )

    def test_exhausted_retries_are_a_retryable_connection_error(self):
        with self._unreachable():
            out = run(ArchiveFetcher("20260101").fetch_single("etsy.com"))
        self.assertEqual(out.error_code, ErrorCode.CONNECTION_ERROR.value)
        self.assertIn(ErrorCode(out.error_code), RETRYABLE)

    def test_archive_server_errors_are_retryable(self):
        from wayback.exceptions import MementoPlaybackError, WaybackException

        for error in (
            WaybackException("503 Server Error: Service Unavailable for url: x"),
            MementoPlaybackError(
                "503 error while loading memento at https://example.org/"
            ),
        ):
            with (
                self.subTest(error=type(error).__name__),
                patch.object(ArchiveFetcher, "_fetch_html", side_effect=error),
            ):
                out = run(ArchiveFetcher("20260101").fetch_single("etsy.com"))
                self.assertEqual(out.error_code, ErrorCode.CONNECTION_ERROR.value)

    def test_a_live_timeout_stays_a_timeout(self):
        """Before, this became a permanent cannot_classify."""
        live = FetchResult(
            url="https://etsy.com/",
            success=False,
            error="Page.goto: Timeout 30000ms exceeded",
            error_code=ErrorCode.TIMEOUT.value,
        )
        with self._unreachable():
            out = run(PlaywrightFetcher()._archive_fallback(live))
        self.assertEqual(out.error_code, ErrorCode.TIMEOUT.value)


class TestArchivedChallengePage(unittest.TestCase):
    """archive.org sometimes captured the bot wall instead of the site."""

    def test_an_archived_challenge_is_not_content(self):
        challenge = (
            "<html><head><title>Just a moment...</title></head><body><p>"
            + "Checking your browser before accessing the site, please wait. " * 5
            + "</p><script>window._cf_chl_opt={cvId:'3'}</script></body></html>"
        )
        fetcher = ArchiveFetcher("20260726")
        capture = record(datetime(2026, 7, 25, tzinfo=UTC))
        with patch.object(
            fetcher, "_fetch_html", return_value=(capture, challenge, "")
        ):
            out = run(fetcher.fetch_single("etsy.com"))
        self.assertFalse(out.success)
        self.assertEqual(out.error_code, ErrorCode.NO_ARCHIVE_SNAPSHOT.value)
        self.assertIn("cloudflare", out.error)


class TestStalenessBound(unittest.TestCase):
    """How old a capture may be and still stand in for the live page."""

    def test_recent_capture_is_accepted(self):
        target = datetime(2026, 7, 26, tzinfo=UTC)
        fetcher = ArchiveFetcher("20260726", max_age_days=365)
        with (
            patch.object(
                fetcher,
                "find_closest_record",
                return_value=record(target - timedelta(days=2)),
            ),
            patch.object(fetcher, "_client") as client,
        ):
            memento = client.return_value.__enter__.return_value.get_memento
            memento.return_value = SimpleNamespace(
                text="<html>shop</html>", close=lambda: None
            )
            rec, html, why = fetcher._fetch_html("etsy.com")
        self.assertIsNotNone(rec)
        self.assertEqual(why, "")

    def test_stale_capture_is_refused(self):
        """sciencemag.org's nearest capture is from 2021 -- not today's site."""
        target = datetime(2026, 7, 26, tzinfo=UTC)
        fetcher = ArchiveFetcher("20260726", max_age_days=365)
        with patch.object(
            fetcher,
            "find_closest_record",
            return_value=record(target - timedelta(days=1790)),
        ):
            rec, html, why = fetcher._fetch_html("sciencemag.org")
        self.assertIsNone(rec)
        self.assertEqual(html, "")
        self.assertIn("older than the 365-day limit", why)

    def test_no_bound_accepts_any_capture(self):
        """A deliberate historical request wants the old capture."""
        target = datetime(2010, 1, 1, tzinfo=UTC)
        fetcher = ArchiveFetcher("20100101")
        self.assertIsNone(fetcher.max_age)
        with (
            patch.object(
                fetcher,
                "find_closest_record",
                return_value=record(target - timedelta(days=300)),
            ),
            patch.object(fetcher, "_client") as client,
        ):
            memento = client.return_value.__enter__.return_value.get_memento
            memento.return_value = SimpleNamespace(
                text="<html>2009 cnn</html>", close=lambda: None
            )
            rec, _, why = fetcher._fetch_html("cnn.com")
        self.assertIsNotNone(rec)
        self.assertEqual(why, "")


class _ConnectRecorder(BaseHTTPRequestHandler):
    """A proxy that records each CONNECT and refuses it."""

    asked: ClassVar[list[str]] = []

    def do_CONNECT(self):
        type(self).asked.append(f"CONNECT {self.path} {self.headers['User-Agent']}")
        self.send_response(403)
        self.end_headers()

    def log_message(self, format, *args):
        pass


class TestArchiveTrafficTakesTheSettings(unittest.TestCase):
    """archive.org requests use the package's proxy, user agent, timeout and limits."""

    def setUp(self):
        from piedomains.config import configure, get_config

        keys = ("proxy_server", "user_agent", "archive_timeout", "archive_retries")
        self.addCleanup(configure, **{k: getattr(get_config(), k) for k in keys})

    def test_lookups_go_through_the_proxy_with_our_user_agent(self):
        from piedomains.config import configure

        _ConnectRecorder.asked = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ConnectRecorder)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        configure(
            proxy_server=f"http://127.0.0.1:{server.server_address[1]}",
            user_agent="piedomains-test/1",
            archive_retries=0,
        )
        # The proxy refuses, so the lookup fails; what matters is where it went.
        with self.assertRaises(WaybackRetryError):
            ArchiveFetcher("20260726").find_closest_record("site.example")
        self.assertEqual(len(_ConnectRecorder.asked), 1)
        self.assertTrue(
            _ConnectRecorder.asked[0].startswith("CONNECT web.archive.org:443"),
            _ConnectRecorder.asked,
        )

    def test_an_environment_proxy_does_not_override_the_setting(self):
        from piedomains.config import configure

        _ConnectRecorder.asked = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ConnectRecorder)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        configure(
            proxy_server=f" http://127.0.0.1:{server.server_address[1]} ",
            archive_retries=0,
        )
        # Port 9 (discard) on loopback: a request sent there fails differently
        # and never reaches the recorder.
        with (
            patch.dict(
                "os.environ",
                {
                    "HTTPS_PROXY": "http://127.0.0.1:9",
                    "https_proxy": "http://127.0.0.1:9",
                },
            ),
            self.assertRaises(WaybackRetryError),
        ):
            ArchiveFetcher("20260726").find_closest_record("site.example")
        self.assertEqual(len(_ConnectRecorder.asked), 1, _ConnectRecorder.asked)

    def test_sessions_take_the_timeout_and_user_agent(self):
        from piedomains.config import configure

        configure(archive_timeout=7, user_agent="piedomains-test/1")
        session = ArchiveFetcher("20260726")._client().session
        self.assertEqual(session.timeout, 7)
        self.assertEqual(session.headers["User-Agent"], "piedomains-test/1")

    def test_separate_lookups_share_one_rate_limit(self):
        first = ArchiveFetcher("20260726")._client().session
        second = ArchiveFetcher("20100101")._client().session
        for path in ("/cdx", "/"):
            self.assertIs(first.rate_limts[path], second.rate_limts[path])

    def test_a_zero_day_bound_is_a_bound(self):
        self.assertEqual(
            ArchiveFetcher("20260726", max_age_days=0).max_age, timedelta(0)
        )


if __name__ == "__main__":
    unittest.main()
