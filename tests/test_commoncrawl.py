"""Tests for the Common Crawl source and fallback.

Offline tests stand ``cdx-toolkit`` in with a fake: the index server answered 504 for
hours during development. What they pin down is Common Crawl's published guidance --
one request at a time, a bounded wait, and 24 hours of silence after a 403 -- and where
the fallback sits: after archive.org, and for robots.txt refusals too.
"""

import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from piedomains.config import configure, get_config
from piedomains.fetch import ArchiveFetcher, FetchResult, PlaywrightFetcher, commoncrawl
from piedomains.fetch.commoncrawl import CommonCrawlFetcher, RefusedError
from piedomains.outcomes import ErrorCode

PAGE = (
    "<html><head><title>Example Bank</title></head><body>"
    + " ".join(["checking savings loans mortgage rates branch"] * 20)
    + "</body></html>"
).encode()


def run(coro):
    return asyncio.run(coro)


class _Capture(dict):
    def __init__(self, timestamp, url="https://www.example.com/", body=PAGE):
        super().__init__(timestamp=timestamp, url=url)
        self.content = body


class _Fetcher:
    def __init__(self, captures=(), error=None):
        self.captures, self.error, self.calls = list(captures), error, []

    def get(self, url, **params):
        self.calls.append((url, params))
        if self.error:
            raise self.error
        return self.captures


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


class _Isolated(unittest.TestCase):
    """No real fetcher, no real pause file, no pause left over between tests."""

    def setUp(self):
        commoncrawl._fetchers.clear()
        commoncrawl._paused_until = 0.0
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pause_file = Path(tmp.name) / "paused-until"
        patcher = patch.object(commoncrawl, "PAUSE_FILE", self.pause_file)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(setattr, commoncrawl, "_paused_until", 0.0)
        for name, value in (("LOOKUP_GAP", 0.0), ("_last_lookup_ended", 0.0)):
            patcher = patch.object(commoncrawl, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _with(self, fetcher):
        """Stand ``fetcher`` in for cdx-toolkit, and look up in this process."""

        async def in_process(url, crawls, seconds, limit):
            return commoncrawl.fetch_page(url, crawls=crawls)

        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(commoncrawl, "_fetcher", return_value=fetcher))
        stack.enter_context(patch.object(commoncrawl, "_lookup", in_process))
        return stack

    def _worker(self, code):
        """Run ``code`` as the lookup's child process."""
        return patch.object(
            commoncrawl, "_worker_argv", return_value=[sys.executable, "-c", code]
        )


class TestFetchPage(_Isolated):
    def test_the_newest_capture_wins(self):
        old = _Capture("20260101000000", body=b"old")
        new = _Capture("20261201000000", body=b"new")
        with self._with(_Fetcher([new, old])):
            found = commoncrawl.fetch_page("example.com")
        self.assertEqual(found, ("new", "20261201000000", "https://www.example.com/"))

    def test_asks_for_the_page_that_was_requested(self):
        cases = {
            "Example.COM": "example.com/",
            "https://example.com:443/a/b?x=1": "example.com/a/b?x=1",
            "http://example.com/a": "example.com/a",
        }
        for typed, key in cases.items():
            fetcher = _Fetcher()
            with self.subTest(typed=typed), self._with(fetcher):
                commoncrawl.fetch_page(typed)
                self.assertEqual(fetcher.calls[0][0], key)

    def test_a_page_on_another_port_is_not_asked_about(self):
        fetcher = _Fetcher()
        with self._with(fetcher):
            self.assertIsNone(commoncrawl.fetch_page("https://example.com:8443/"))
        self.assertEqual(fetcher.calls, [])

    def test_the_filter_and_limit(self):
        fetcher = _Fetcher()
        with self._with(fetcher):
            commoncrawl.fetch_page("example.com")
        url, params = fetcher.calls[0]
        self.assertEqual(params["filter"], ["status:200", "mime-detected:text/html"])
        # One capture: cdx-toolkit stops at the first crawl that has it.
        self.assertEqual(params["limit"], 1)

    def test_no_capture_is_none(self):
        with self._with(_Fetcher()):
            self.assertIsNone(commoncrawl.fetch_page("example.com"))

    def test_an_input_naming_no_host_queries_nothing(self):
        fetcher = _Fetcher()
        with self._with(fetcher):
            self.assertIsNone(commoncrawl.fetch_page("not a domain"))
        self.assertEqual(fetcher.calls, [])

    def test_bytes_that_are_not_utf8_do_not_raise(self):
        with self._with(_Fetcher([_Capture("20261201000000", body=b"ol\xe9")])):
            html, _, _ = commoncrawl.fetch_page("example.com")
        self.assertEqual(html, "ol\ufffd")

    def test_a_403_is_a_refusal_and_other_errors_pass_through(self):
        with self._with(_Fetcher(error=_http_error(403))):
            self.assertRaises(RefusedError, commoncrawl.fetch_page, "example.com")
        with self._with(_Fetcher(error=_http_error(500))):
            self.assertRaises(requests.HTTPError, commoncrawl.fetch_page, "example.com")


class TestPolicy(_Isolated):
    def setUp(self):
        super().setUp()
        old = get_config()
        self.addCleanup(
            configure,
            commoncrawl_fallback=old.commoncrawl_fallback,
            commoncrawl_max_failures=old.commoncrawl_max_failures,
            commoncrawl_timeout=old.commoncrawl_timeout,
        )
        configure(commoncrawl_fallback=True, commoncrawl_max_failures=2)

    def test_real_client_does_not_retry_a_denial(self):
        import cdx_toolkit

        response = requests.Response()
        response.status_code = 403
        endpoint = "https://index.commoncrawl.org/CC-MAIN-2026-01-index"
        with (
            patch.object(cdx_toolkit, "get_cc_endpoints", return_value=[endpoint]),
            patch.object(requests, "get", return_value=response) as get,
        ):
            self.assertRaises(
                RefusedError, commoncrawl.fetch_page, "example.com", crawls=1
            )
        get.assert_called_once()

    def test_failure_limit_resets_on_miss_and_new_collection(self):
        from piedomains import DataCollector

        collector = DataCollector(str(self.pause_file.parent))

        def fetch(url, _path):
            live = _failed(ErrorCode.ROBOTS_BLOCKED.value, url.split("/")[2])
            return run(collector.fetcher._commoncrawl_fallback(live, live.error_code))

        with (
            patch.object(collector.fetcher, "fetch_both", fetch),
            patch.object(
                commoncrawl,
                "_lookup",
                side_effect=[
                    TimeoutError(),
                    None,
                    TimeoutError(),
                    RuntimeError("failed"),
                    None,
                ],
            ) as lookup,
        ):
            first = collector.collect([f"{c}.example" for c in "abcde"])
            second = collector.collect(["z.example"])
        self.assertEqual(
            [d["commoncrawl_status"] for d in first["domains"]],
            ["timeout", "no_capture", "timeout", "error", "skipped_after_failures"],
        )
        self.assertEqual(first["summary"]["commoncrawl"]["skipped_after_failures"], 1)
        self.assertEqual(second["domains"][0]["commoncrawl_status"], "no_capture")
        self.assertEqual(lookup.await_count, 5)
        self.assertFalse(self.pause_file.exists())

    def test_denied_and_skipped_reach_the_report(self):
        from piedomains import DomainClassifier

        def fetch(fetcher, url, _path):
            live = FetchResult(
                url,
                False,
                error="live failed",
                error_code=ErrorCode.ROBOTS_BLOCKED.value,
            )
            return run(fetcher._commoncrawl_fallback(live, live.error_code))

        classifier = DomainClassifier(cache_dir=str(self.pause_file.parent))
        with (
            patch.object(PlaywrightFetcher, "fetch_both", fetch),
            patch.object(
                commoncrawl, "_lookup", side_effect=RefusedError("403")
            ) as lookup,
        ):
            output = classifier.classify(["a.example", "b.example"])
        lookup.assert_awaited_once()
        self.assertEqual(
            output["report"]["commoncrawl"], {"denied": 1, "skipped_after_denial": 1}
        )
        rows = output["results"]
        self.assertEqual(rows[0]["error_code"], ErrorCode.ROBOTS_BLOCKED.value)
        self.assertIn("403", rows[0]["error"])
        self.assertEqual(rows[1]["commoncrawl_status"], "skipped_after_denial")

    def test_queue_timeout_does_not_count_as_a_server_failure(self):
        configure(commoncrawl_timeout=0.02, commoncrawl_max_failures=1)
        fetcher = CommonCrawlFetcher()
        with patch.object(commoncrawl, "_lookup", return_value=None) as lookup:
            with commoncrawl._one_at_a_time:
                first = run(fetcher.fetch_single("example.com"))
            second = run(fetcher.fetch_single("example.org"))
        self.assertEqual(first.commoncrawl_status, "queue_timeout")
        self.assertEqual(second.commoncrawl_status, "no_capture")
        lookup.assert_awaited_once()


class TestFetcher(_Isolated):
    def test_a_capture_becomes_a_commoncrawl_page(self):
        with self._with(_Fetcher([_Capture("20261201000000")])):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertTrue(out.success, out.error)
        self.assertEqual(out.source, "commoncrawl")
        self.assertEqual(out.snapshot_timestamp, "20261201000000")
        self.assertEqual(out.title, "Example Bank")
        self.assertEqual(out.screenshot_path, "")

    def test_no_capture_is_no_snapshot(self):
        with self._with(_Fetcher()):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(out.error_code, ErrorCode.NO_ARCHIVE_SNAPSHOT.value)

    def test_a_stub_capture_is_thin_not_content(self):
        with self._with(_Fetcher([_Capture("20261201000000", body=b"<p>hi</p>")])):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertFalse(out.success)
        self.assertEqual(out.error_code, ErrorCode.THIN_CONTENT.value)

    def test_a_refusal_pauses_for_24_hours_on_disk(self):
        with self._with(_Fetcher(error=_http_error(403))):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(out.error_code, ErrorCode.CONNECTION_ERROR.value)
        until = float(self.pause_file.read_text())
        self.assertAlmostEqual(until - time.time(), 24 * 3600, delta=60)

    def test_a_proxied_run_does_not_reach_common_crawl(self):
        before = get_config().proxy_server
        port = 3128  # never contacted: the fetcher refuses before any request
        configure(proxy_server=f"http://127.0.0.1:{port}")
        self.addCleanup(configure, proxy_server=before)
        fetcher = _Fetcher([_Capture("20261201000000")])
        with self._with(fetcher):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(fetcher.calls, [])
        self.assertFalse(out.success)

    def test_while_paused_nothing_is_asked(self):
        self.pause_file.write_text(str(time.time() + 3600))
        fetcher = _Fetcher([_Capture("20261201000000")])
        with self._with(fetcher):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(fetcher.calls, [])
        self.assertIn("paused", out.error)

    # unittest's own marker, which both runners honor.
    @unittest.skipIf(sys.platform == "win32", "os.kill(pid, 0) terminates on Windows")
    def test_a_slow_lookup_is_killed_at_the_deadline(self):
        # The child records that it started, then would make requests for 30 s.
        marker = self.pause_file.with_name("alive")
        code = (
            "import os, pathlib, time; "
            f"p = pathlib.Path({str(marker)!r}); p.write_text(str(os.getpid())); "
            "time.sleep(30)"
        )
        before = get_config().commoncrawl_timeout
        configure(commoncrawl_timeout=1.0)
        self.addCleanup(configure, commoncrawl_timeout=before)
        started = time.time()
        with self._worker(code):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertLess(time.time() - started, 5)
        self.assertEqual(out.error_code, ErrorCode.TIMEOUT.value)
        self.assertEqual(commoncrawl.paused_until(), 0)
        self.assertFalse(self.pause_file.exists())
        # Killed, not abandoned: the child is gone.
        self.assertFalse(_alive(int(marker.read_text())))

    def test_a_refusal_from_the_child_is_kept(self):
        code = (
            "import json; "
            "print(json.dumps({'kind': 'refused', 'detail': '403 Forbidden'}))"
        )
        with self._worker(code):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(out.error_code, ErrorCode.CONNECTION_ERROR.value)
        self.assertTrue(self.pause_file.exists())

    def test_the_child_looks_the_page_up(self):
        """The real child process, with no network: an input naming no host."""
        found = run(commoncrawl._lookup("not a domain", 3, 30, 10**6))
        self.assertIsNone(found)

    def test_the_child_ignores_modules_in_the_working_directory(self):
        with TemporaryDirectory() as cwd:
            marker = Path(cwd) / "planted-ran"
            (Path(cwd) / "json.py").write_text(
                f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')\n"
            )
            before = os.getcwd()
            os.chdir(cwd)
            try:
                found = run(commoncrawl._lookup("not a domain", 3, 30, 10**6))
            finally:
                os.chdir(before)
            self.assertIsNone(found)
            self.assertFalse(marker.exists())

    def test_a_pause_recorded_during_the_gap_is_honored(self):
        called = []

        async def lookup(*args):
            called.append(args)

        async def gap(_seconds):
            self.pause_file.write_text(str(time.time() + 3600))

        with (
            patch.object(commoncrawl, "_lookup", lookup),
            patch.object(commoncrawl.asyncio, "sleep", gap),
        ):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(called, [])
        self.assertIn("paused", out.error)

    def test_lookups_never_overlap(self):
        active, peak = 0, 0

        async def lookup(url, crawls, seconds, limit):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.05)
            active -= 1

        async def both():
            await asyncio.gather(
                CommonCrawlFetcher().fetch_single("a.example"),
                CommonCrawlFetcher().fetch_single("b.example"),
            )

        with patch.object(commoncrawl, "_lookup", lookup):
            run(both())
        self.assertEqual(peak, 1)

    def test_a_refusal_stops_the_lookup_waiting_behind_it(self):
        calls = []

        async def lookup(url, crawls, seconds, limit):
            calls.append(url)
            await asyncio.sleep(0.05)
            raise RefusedError("403")

        async def both():
            return await asyncio.gather(
                CommonCrawlFetcher().fetch_single("a.example"),
                CommonCrawlFetcher().fetch_single("b.example"),
            )

        with patch.object(commoncrawl, "_lookup", lookup):
            run(both())
        self.assertEqual(len(calls), 1)


def _alive(pid):
    """Whether a process exists. POSIX only: on Windows os.kill terminates it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers; reap it if it is ours.
    with contextlib.suppress(ChildProcessError):
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    return True


class TestChild(_Isolated):
    """The child process's own side: what it records and what it sends back."""

    def _run_main(self, found=None, error=None, limit=10**6):
        out = io.BytesIO()
        with (
            patch.object(
                commoncrawl, "fetch_page", return_value=found, side_effect=error
            ),
            patch.object(commoncrawl, "_watch"),
            patch.object(commoncrawl.sys, "stdout", SimpleNamespace(buffer=out)),
        ):
            commoncrawl._main(["example.com", "3", "30", str(limit), str(os.getpid())])
        return out.getvalue()

    def test_the_child_records_a_refusal_before_answering(self):
        sent = self._run_main(error=RefusedError("403"))
        self.assertEqual(json.loads(sent)["kind"], "refused")
        until = float(self.pause_file.read_text())
        self.assertAlmostEqual(until - time.time(), 24 * 3600, delta=60)

    def test_an_oversized_capture_is_not_sent(self):
        page = "水" * 1000
        sent = self._run_main(
            found=(page, "20261201000000", "https://example.com/"), limit=500
        )
        self.assertLess(len(sent), 200)
        answer = json.loads(sent)
        self.assertEqual(answer["kind"], "too_large")
        self.assertEqual(answer["timestamp"], "20261201000000")

    def test_the_answer_is_utf8_whatever_the_terminal(self):
        sent = self._run_main(
            found=("a+b 水", "20261201000000", "https://example.com/a+b")
        )
        self.assertEqual(json.loads(sent.decode("utf-8"))["found"][0], "a+b 水")

    def test_too_large_becomes_content_too_large(self):
        async def lookup(*args):
            raise commoncrawl.TooLargeError("over", "20261201000000")

        with patch.object(commoncrawl, "_lookup", lookup):
            out = run(CommonCrawlFetcher().fetch_single("example.com"))
        self.assertEqual(out.error_code, ErrorCode.CONTENT_TOO_LARGE.value)
        self.assertEqual(out.snapshot_timestamp, "20261201000000")

    def test_the_child_ends_itself_when_its_parent_dies(self):
        marker = self.pause_file.with_name("outlived")
        child = (
            "import os, pathlib, threading, time; "
            "from piedomains.fetch.commoncrawl import _watch; "
            "threading.Thread(target=_watch, args=(30, os.getppid()), daemon=True).start(); "
            f"time.sleep(3); pathlib.Path({str(marker)!r}).write_text('x')"
        )
        # The parent holds the child's stdin, as _lookup does, then dies at once.
        parent = (
            "import subprocess, sys, os; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}], "
            "stdin=subprocess.PIPE); os._exit(0)"
        )
        subprocess.run([sys.executable, "-c", parent], check=True, timeout=30)  # noqa: S603 -- our own code string
        time.sleep(4)
        self.assertFalse(marker.exists())

    @unittest.skipIf(sys.platform == "win32", "needs fork")
    def test_the_child_ends_itself_when_a_forked_sibling_keeps_the_pipe(self):
        marker = self.pause_file.with_name("outlived")
        child = (
            "import os, pathlib, sys, threading, time; "
            "from piedomains.fetch.commoncrawl import _watch; "
            "threading.Thread(target=_watch, args=(30, int(sys.argv[1])), "
            "daemon=True).start(); "
            f"time.sleep(3); pathlib.Path({str(marker)!r}).write_text('x')"
        )
        # The sibling inherits the write end of the child's stdin and outlives the
        # parent, so end-of-file never comes; only the parent-id check can work.
        parent = (
            "import subprocess, sys, os, time; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}, str(os.getpid())], "
            "stdin=subprocess.PIPE); "
            "os.fork() or time.sleep(6); os._exit(0)"
        )
        subprocess.run([sys.executable, "-c", parent], timeout=30)  # noqa: S603 -- our own code string
        time.sleep(4)
        self.assertFalse(marker.exists())

    def test_a_canceled_lookup_finishes_with_output_unread(self):
        # Megabytes of output nobody reads: asyncio pauses the pipe, and a pipe
        # paused before end-of-file keeps Process.wait() from ever returning.
        code = (
            "import sys, time; sys.stdout.buffer.write(b'x' * 8_000_000); "
            "sys.stdout.buffer.flush(); time.sleep(30)"
        )

        _stdouts = []
        spawn = asyncio.create_subprocess_exec

        async def spawn_and_keep(*args, **kwargs):
            proc = await spawn(*args, **kwargs)
            _stdouts.append(proc.stdout)
            return proc

        async def never_read(awaitable, _seconds):
            awaitable.close()
            await asyncio.sleep(3600)

        async def go():
            task = asyncio.create_task(commoncrawl._lookup("example.com", 3, 60, 1))
            # Cancel only once the condition is real: asyncio has paused the pipe.
            async with asyncio.timeout(10):
                while not (_stdouts and _stdouts[0]._paused):
                    await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.wait({task}, timeout=10)
            finished = task.done()
            if not finished:
                # Unstick it so the test can end: reading was all it lacked.
                await _stdouts[0].read()
                await asyncio.wait({task}, timeout=10)
            if not finished:
                return False
            try:
                task.result()
            except asyncio.CancelledError:
                return True
            return False

        with (
            self._worker(code),
            patch.object(commoncrawl.asyncio, "wait_for", never_read),
            patch.object(commoncrawl.asyncio, "create_subprocess_exec", spawn_and_keep),
        ):
            self.assertTrue(run(go()))

    def test_the_child_ends_itself_at_its_deadline(self):
        # Deadline 0.25 s, marker at 0.33 s: a watchdog that only woke every 0.2 s
        # would exit at 0.4 s, after the marker.
        marker = self.pause_file.with_name("outlived")
        child = (
            "import os, pathlib, threading, time; "
            "from piedomains.fetch.commoncrawl import _watch; "
            "threading.Thread(target=_watch, args=(0.25, os.getppid()), daemon=True).start(); "
            f"time.sleep(0.33); pathlib.Path({str(marker)!r}).write_text('x')"
        )
        # stdin held open, so only the deadline can end it.
        proc = subprocess.Popen([sys.executable, "-c", child], stdin=subprocess.PIPE)  # noqa: S603 -- our own code string
        try:
            self.assertEqual(proc.wait(timeout=10), 3)
        finally:
            proc.stdin.close()
        self.assertFalse(marker.exists())


class TestCrawlSelection(unittest.TestCase):
    """The crawl count, read by the real cdx-toolkit against a made-up crawl list."""

    def test_the_newest_n_crawls_are_asked(self):
        import cdx_toolkit

        crawls = [
            f"https://index.commoncrawl.org/CC-MAIN-2026-{w:02d}-index"
            for w in range(1, 13)
        ]
        for n in (1, 3, 10, 12):
            commoncrawl._fetchers.clear()
            with (
                self.subTest(n=n),
                patch.object(
                    cdx_toolkit, "get_cc_endpoints", return_value=sorted(crawls)
                ),
            ):
                selected = commoncrawl._fetcher(n).customize_index_list({})
                self.assertEqual(len(selected), n)
                self.assertIn(crawls[-1], selected)
        commoncrawl._fetchers.clear()


def _failed(code, domain="example.com"):
    return FetchResult(
        url=f"https://{domain}/", success=False, error="live failed", error_code=code
    )


def _page(source):
    return FetchResult(
        url="https://example.com/", success=True, html="<p>x</p>", source=source
    )


class TestFallback(unittest.TestCase):
    """Where Common Crawl sits: after archive.org, on the same verdicts plus robots."""

    def setUp(self):
        configure(commoncrawl_fallback=True)
        self.addCleanup(configure, commoncrawl_fallback=False)

    def _chain(self, live, archive, cc):
        with (
            patch.object(ArchiveFetcher, "fetch_single", return_value=archive) as a,
            patch.object(CommonCrawlFetcher, "fetch_single", return_value=cc) as c,
        ):
            out = run(PlaywrightFetcher()._fallback(live))
        return out, a, c

    def test_archive_first_and_common_crawl_not_asked_when_it_answers(self):
        out, a, c = self._chain(
            _failed(ErrorCode.BOT_BLOCKED.value), _page("archive"), None
        )
        self.assertEqual(out.source, "archive")
        c.assert_not_called()

    def test_common_crawl_when_archive_has_nothing(self):
        none = _failed(ErrorCode.NO_ARCHIVE_SNAPSHOT.value)
        out, a, c = self._chain(
            _failed(ErrorCode.BOT_BLOCKED.value), none, _page("commoncrawl")
        )
        a.assert_called_once()
        self.assertEqual(out.source, "commoncrawl")
        self.assertEqual(out.url, "https://example.com/")

    def test_robots_refusals_skip_archive_and_go_to_common_crawl(self):
        out, a, c = self._chain(
            _failed(ErrorCode.ROBOTS_BLOCKED.value), None, _page("commoncrawl")
        )
        a.assert_not_called()
        self.assertTrue(out.success)

    def test_a_common_crawl_miss_keeps_the_verdict(self):
        miss = _failed(ErrorCode.NO_ARCHIVE_SNAPSHOT.value)
        out, _, _ = self._chain(_failed(ErrorCode.ROBOTS_BLOCKED.value), None, miss)
        self.assertEqual(out.error_code, ErrorCode.ROBOTS_BLOCKED.value)

    def test_an_unanswered_lookup_keeps_the_domain_retryable(self):
        # archive.org's miss makes the verdict terminal; Common Crawl never answered.
        archive_miss = _failed(ErrorCode.NO_ARCHIVE_SNAPSHOT.value)
        for cc_code in (ErrorCode.TIMEOUT.value, ErrorCode.CONNECTION_ERROR.value):
            with self.subTest(cc=cc_code):
                out, _, _ = self._chain(
                    _failed(ErrorCode.DNS_ERROR.value), archive_miss, _failed(cc_code)
                )
                self.assertEqual(out.error_code, ErrorCode.DNS_ERROR.value)

    def test_a_definite_miss_everywhere_is_cannot_classify(self):
        out, _, _ = self._chain(
            _failed(ErrorCode.DNS_ERROR.value),
            _failed(ErrorCode.NO_ARCHIVE_SNAPSHOT.value),
            _failed(ErrorCode.NO_ARCHIVE_SNAPSHOT.value),
        )
        self.assertEqual(out.error_code, ErrorCode.CANNOT_CLASSIFY.value)

    def test_verdicts_about_the_page_itself_are_not_sent(self):
        out, a, c = self._chain(_failed(ErrorCode.THIN_CONTENT.value), None, None)
        a.assert_not_called()
        c.assert_not_called()

    def test_disabled_by_config(self):
        configure(commoncrawl_fallback=False)
        out, _, c = self._chain(_failed(ErrorCode.ROBOTS_BLOCKED.value), None, None)
        c.assert_not_called()

    def test_batch_asks_common_crawl_after_archive_stops(self):
        # No waiting: the first refusal ends archive.org for the batch.
        before = get_config().archive_unavailable_wait
        configure(archive_unavailable_wait=0)
        self.addCleanup(configure, archive_unavailable_wait=before)
        limited = _failed(ErrorCode.BOT_BLOCKED.value)
        limited.archive_error_code = ErrorCode.ARCHIVE_RATE_LIMITED.value
        fetched = [_failed(ErrorCode.BOT_BLOCKED.value, d) for d in ("a.com", "b.com")]
        with (
            patch.object(
                PlaywrightFetcher, "_archive_fallback", return_value=limited
            ) as a,
            patch.object(
                CommonCrawlFetcher, "fetch_single", return_value=_page("commoncrawl")
            ) as c,
        ):
            out = run(PlaywrightFetcher()._recover_batch(fetched, ["p", "q"]))
        self.assertEqual(a.call_count, 1)
        self.assertEqual(c.call_count, 2)
        self.assertEqual([r.source for r in out], ["commoncrawl"] * 2)


def test_a_text_only_page_is_served_from_the_cache(tmp_path):
    from piedomains import DataCollector

    page = FetchResult(
        "https://a.example/", True, html=PAGE.decode(), source="commoncrawl"
    )
    collector = DataCollector(str(tmp_path))
    with patch.object(collector.fetcher, "fetch_both", return_value=page) as fetch:
        first = collector.collect(["a.example"])["domains"][0]
        second = collector.collect(["a.example"])["domains"][0]
    assert fetch.call_count == 1
    assert (first["cached"], second["cached"]) == (False, True)
    assert second["source"] == "commoncrawl"
    assert second["commoncrawl_status"] == "cached"
    assert second["image_path"] is None


def test_a_stray_screenshot_beside_a_text_only_live_record_is_no_hit(tmp_path):
    from piedomains import DataCollector

    page = FetchResult("https://a.example/", True, html=PAGE.decode(), source="live")
    collector = DataCollector(str(tmp_path))
    with patch.object(collector.fetcher, "fetch_both", return_value=page) as fetch:
        collector.collect(["a.example"])
        (tmp_path / "images" / "a.example.png").write_bytes(b"not this page")
        again = collector.collect(["a.example"])["domains"][0]
    assert fetch.call_count == 2
    assert again["cached"] is False


@pytest.mark.integration
@pytest.mark.live
class TestLive(unittest.TestCase):
    """One real homepage; skips when Common Crawl does not answer in time."""

    def test_a_real_homepage(self):
        out = run(CommonCrawlFetcher().fetch_single("onemainfinancial.com"))
        if not out.success:
            self.skipTest(f"Common Crawl did not answer: {out.error}")
        self.assertEqual(out.source, "commoncrawl")
        self.assertEqual(len(out.snapshot_timestamp), 14)
        self.assertIn("OneMain", out.title)


if __name__ == "__main__":
    unittest.main()
