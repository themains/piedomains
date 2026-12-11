"""Settings: typed, validated, and read from the environment."""

import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from piedomains.config import Config, configure, get_config, set_config


class TestConfig(unittest.TestCase):
    """Test configuration functionality."""

    def setUp(self):
        self.original_config = get_config()

    def tearDown(self):
        set_config(self.original_config)

    def test_default_config_values(self):
        config = Config()

        self.assertEqual(config.http_timeout, 10)
        self.assertEqual(config.playwright_timeout, 30000)
        self.assertTrue(config.playwright_headless)
        self.assertEqual(config.max_parallel, 4)

    def test_config_properties(self):
        self.assertEqual(Config().http_timeout, 10)

    def test_config_override(self):
        """Overrides are typed; a name that is not a setting is an error."""
        config = Config(http_timeout=20)
        self.assertEqual(config.http_timeout, 20)
        self.assertEqual(config.playwright_timeout, 30000)
        with self.assertRaises(ValidationError):
            Config(custom_setting="test_value")

    def test_config_set_and_get(self):
        """Assignment is validated: a wrong type or an out-of-range value raises."""
        config = Config()
        config.http_timeout = 15
        self.assertEqual(config.http_timeout, 15)
        for name, value in [
            ("http_timeout", "soon"),
            ("http_timeout", 0),
            ("multilabel_threshold", 1.5),
            ("extractor", "readability"),
        ]:
            with (
                self.subTest(name=name, value=value),
                self.assertRaises(ValidationError),
            ):
                setattr(config, name, value)

    def test_config_update(self):
        """configure() changes several settings and refuses a misspelled one."""
        set_config(Config())
        configure(http_timeout=15, crawl_delay=0)
        self.assertEqual(get_config().http_timeout, 15)
        self.assertEqual(get_config().crawl_delay, 0)
        with self.assertRaisesRegex(ValueError, "archive_falback"):
            configure(archive_falback=False)

    @patch.dict(
        os.environ,
        {
            "PIEDOMAINS_HTTP_TIMEOUT": "25",
            "PIEDOMAINS_ALLOW_HOSTS": "intranet.example, 10.0.0.5",
            "PIEDOMAINS_USER_AGENT": "Custom Agent",
            "PIEDOMAINS_ARCHIVE_FALLBACK": "false",
            # Read by the logging module, not a setting: must not be refused.
            "PIEDOMAINS_LOG_LEVEL": "WARNING",
        },
    )
    def test_environment_variable_loading(self):
        config = Config()

        self.assertEqual(config.http_timeout, 25)
        self.assertEqual(config.user_agent, "Custom Agent")
        self.assertEqual(config.allow_hosts, ["intranet.example", "10.0.0.5"])
        self.assertFalse(config.archive_fallback)

    @patch.dict(os.environ, {"PIEDOMAINS_HTTP_TIMEOUT": "invalid_number"})
    def test_invalid_environment_variable(self):
        """An invalid value raises; it used to log a warning and use the default."""
        with self.assertRaises(ValidationError):
            Config()

    def test_global_config_functions(self):
        self.assertIs(get_config(), get_config())

        new_config = Config(http_timeout=42)
        set_config(new_config)
        self.assertIs(get_config(), new_config)

        configure(http_timeout=99)
        self.assertEqual(get_config().http_timeout, 99)

    def test_user_agent_property(self):
        """The crawler identifies itself and offers a way to be contacted.

        This used to assert ``"Mozilla" in user_agent``, pinning a string that
        impersonated Chrome on macOS. That contradicted the project's own stated position
        in ``blocking.py`` -- "detection plus an archive.org fallback is the honest
        response rather than an evasion arms race" -- and it did not even work, because
        DataDome and Cloudflare fingerprint TLS and HTTP/2 rather than the UA string.
        """
        config = Config()
        user_agent = config.user_agent

        self.assertIsInstance(user_agent, str)
        self.assertTrue(user_agent.startswith("piedomains/"))
        # A contact URL an operator can use to ask us to stop.
        self.assertIn("github.com/themains/piedomains", user_agent)
        for impersonated in ("Mozilla", "Chrome", "Safari", "AppleWebKit"):
            self.assertNotIn(impersonated, user_agent)


class TestScreenshotScale(unittest.TestCase):
    """Capture resolution, and the fact that one place decides it.

    The three browser-context call sites each used to spell out their own settings, so a
    change to one silently skipped the others and screenshots taken by the batch path
    could differ from those taken by the single path.
    """

    def test_scale_defaults_to_one(self):
        """1x because the model reads 224px; 4x the pixels would only be discarded."""
        self.assertEqual(get_config().screenshot_scale, 1)

    def test_scale_reaches_the_browser_context(self):
        from piedomains.fetchers import BaseFetcher

        self.assertEqual(BaseFetcher()._context_kwargs()["device_scale_factor"], 1)

    def test_a_raised_scale_is_honoured(self):
        from piedomains.fetchers import BaseFetcher

        config = get_config()
        original = config.screenshot_scale
        try:
            config.screenshot_scale = 2
            self.assertEqual(BaseFetcher()._context_kwargs()["device_scale_factor"], 2)
        finally:
            config.screenshot_scale = original

    def test_every_context_setting_comes_from_one_place(self):
        """A missing key here means one capture path diverges from the others."""
        from piedomains.fetchers import BaseFetcher

        kwargs = BaseFetcher()._context_kwargs()
        self.assertEqual(
            set(kwargs),
            {
                "user_agent",
                "viewport",
                "device_scale_factor",
                "accept_downloads",
                "service_workers",
            },
        )


if __name__ == "__main__":
    unittest.main()


class TestEverySettingIsRead(unittest.TestCase):
    """A setting nothing reads is a promise the package does not keep."""

    def test_every_default_setting_is_read_somewhere(self):
        import re as _re
        from pathlib import Path

        import piedomains

        src = Path(piedomains.__file__).parent
        code = "\n".join(
            p.read_text(encoding="utf-8")
            for p in src.rglob("*.py")
            if p.name != "config.py"
        )
        unread = [
            key
            for key in Config.model_fields
            if not _re.search(rf"[\"']{key}[\"']|\.{key}\b", code)
        ]
        self.assertEqual(unread, [])


def test_each_fetcher_uses_its_own_parallelism_setting(tmp_path):
    """The collector filled in the live max_parallel, so archive_max_parallel was ignored."""
    from piedomains.data_collector import DataCollector

    live = DataCollector(cache_dir=str(tmp_path))
    archive = DataCollector(cache_dir=str(tmp_path), archive_date="20200101")
    explicit = DataCollector(
        cache_dir=str(tmp_path), archive_date="20200101", max_parallel=7
    )
    assert live.fetcher.max_parallel == get_config().max_parallel
    assert archive.fetcher.max_parallel == get_config().archive_max_parallel
    assert explicit.fetcher.max_parallel == 7
