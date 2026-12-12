"""A browser that is not installed is named, and costs only the pages that need it."""

import sys

import pytest
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as TimedOut

from piedomains import DataCollector, DomainClassifier
from piedomains.fetch import FetchResult, PlaywrightFetcher, base, live

NOT_INSTALLED = "BrowserType.launch: Executable doesn't exist at /x/chrome\nbox"
NO_LIBRARIES = "BrowserType.launch: Host system is missing dependencies to run browsers"
CRASHED = (
    "BrowserType.launch: Target page, context or browser has been closed\n"
    "<launching> chrome --user-data-dir=/tmp/run-429/profile"
)
SLOW = "BrowserType.launch: Timeout 180000ms exceeded."


@pytest.fixture
def launch_fails(monkeypatch):
    """Make starting Chromium fail with a message Playwright gives."""

    def arrange(message):
        class Chromium:
            async def launch(self, **_):
                raise (TimedOut if message == SLOW else PlaywrightError)(message)

        class Driver:
            chromium = Chromium()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

        async def refuse_one(_self, url):
            return "private_address" if "intranet" in url else None

        async def allow(_self, _url):
            return True

        monkeypatch.setattr(live, "async_playwright", Driver)
        monkeypatch.setattr(PlaywrightFetcher, "_address_check", refuse_one)
        monkeypatch.setattr(PlaywrightFetcher, "_robots_allow", allow)

    return arrange


def _cache_a_page(collector, monkeypatch, url):
    async def fetch(_self, urls, shots):
        Image.new("RGB", (8, 8)).save(shots[0], format="PNG")
        html = "<p>" + "lamps and tables " * 40 + "</p>"
        return [
            FetchResult(url=urls[0], success=True, html=html, screenshot_path=shots[0])
        ]

    with monkeypatch.context() as patch:
        patch.setattr(PlaywrightFetcher, "fetch_batch", fetch)
        (entry,) = collector.collect_batch([url])["domains"]
    assert entry["fetch_success"]


@pytest.mark.parametrize("collect", ["collect", "collect_batch"])
@pytest.mark.parametrize(
    ("message", "code"),
    [
        (NOT_INSTALLED, "browser_missing"),
        (CRASHED, "unknown"),
        (SLOW, "timeout"),
    ],
)
def test_only_the_pages_that_need_the_browser_fail(
    tmp_path, monkeypatch, launch_fails, collect, message, code
):
    async def ask_archive(*_):
        raise AssertionError("the site did not fail, so the archive is not asked")

    monkeypatch.setattr(PlaywrightFetcher, "_archive_fallback", ask_archive)
    collector = DataCollector(cache_dir=str(tmp_path))
    _cache_a_page(collector, monkeypatch, "cached.example")
    launch_fails(message)
    inputs = ["new.example", "cached.example", "intranet.example"]
    entries = getattr(collector, collect)(inputs)["domains"]
    assert [(e["url"], e["fetch_success"], e["error_code"]) for e in entries] == [
        ("new.example", False, code),
        ("cached.example", True, None),
        ("intranet.example", False, "private_address"),
    ]


@pytest.mark.parametrize(
    ("message", "command"),
    [
        (NOT_INSTALLED, "-m playwright install chromium"),
        (NO_LIBRARIES, "-m playwright install-deps chromium"),
    ],
)
def test_the_row_says_what_to_run(tmp_path, launch_fails, message, command):
    launch_fails(message)
    (row,) = DomainClassifier(str(tmp_path)).classify(["new.example"])["results"]
    assert (row["status"], row["stage"]) == ("failed", "fetch")
    assert (row["error_code"], row["retryable"]) == ("browser_missing", False)
    assert row["error"].endswith(command) and sys.executable in row["error"]


def test_another_launch_failure_is_not_called_a_missing_browser(tmp_path, launch_fails):
    launch_fails(CRASHED)
    (row,) = DomainClassifier(str(tmp_path)).classify(["new.example"])["results"]
    assert row["error_code"] == "unknown" and "has been closed" in row["error"]


@pytest.mark.parametrize(
    ("platform", "python", "quoted"),
    [
        (
            "win32",
            r"C:\Program Files\Py\python.exe",
            r'"C:\Program Files\Py\python.exe"',
        ),
        ("darwin", "/opt/my python/bin/python", "'/opt/my python/bin/python'"),
        ("linux", "/usr/bin/python3", "/usr/bin/python3"),
    ],
)
def test_the_command_is_quoted_for_the_systems_shell(
    monkeypatch, platform, python, quoted
):
    monkeypatch.setattr(base.sys, "platform", platform)
    monkeypatch.setattr(base.sys, "executable", python)
    assert base._playwright_command("install chromium") == (
        f"{quoted} -m playwright install chromium"
    )
