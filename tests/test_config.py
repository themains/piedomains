"""
Test configuration management.
"""

import os
import unittest
from unittest.mock import patch

from piedomains.config import Config, configure, get_config, set_config


class TestConfig(unittest.TestCase):
    """Test configuration functionality."""

    def setUp(self):
        """Set up test fixtures."""
        # Store original config
        self.original_config = get_config()

    def tearDown(self):
        """Clean up test fixtures."""
        # Restore original config
        set_config(self.original_config)

    def test_default_config_values(self):
        """Test default configuration values."""
        config = Config()

        self.assertEqual(config.get("http_timeout"), 10)
        self.assertEqual(config.get("playwright_timeout"), 30000)
        self.assertEqual(config.get("playwright_headless"), True)
        self.assertEqual(config.get("max_retries"), 3)
        self.assertEqual(config.get("retry_delay"), 1)
        self.assertEqual(config.get("max_parallel"), 4)

    def test_config_properties(self):
        """Test configuration property access."""
        config = Config()

        self.assertEqual(config.http_timeout, 10)
        self.assertEqual(config.max_retries, 3)
        self.assertEqual(config.retry_delay, 1)

    def test_config_override(self):
        """Test configuration override with dictionary."""
        override_config = {
            "http_timeout": 20,
            "batch_size": 100,
            "custom_setting": "test_value",
        }

        config = Config(override_config)

        self.assertEqual(config.get("http_timeout"), 20)
        self.assertEqual(config.get("batch_size"), 100)
        self.assertEqual(config.get("custom_setting"), "test_value")
        # Default values should still be present
        self.assertEqual(config.get("playwright_timeout"), 30000)

    def test_config_set_and_get(self):
        """Test setting and getting configuration values."""
        config = Config()

        config.set("test_key", "test_value")
        self.assertEqual(config.get("test_key"), "test_value")

        # Test with default value
        self.assertEqual(config.get("nonexistent_key", "default"), "default")

    def test_config_update(self):
        """Test updating configuration with multiple values."""
        config = Config()

        updates = {"http_timeout": 15, "new_setting": "new_value"}

        config.update(updates)

        self.assertEqual(config.get("http_timeout"), 15)
        self.assertEqual(config.get("new_setting"), "new_value")

    def test_config_to_dict(self):
        """Test converting configuration to dictionary."""
        config = Config({"test_key": "test_value"})
        config_dict = config.to_dict()

        self.assertIsInstance(config_dict, dict)
        self.assertEqual(config_dict["test_key"], "test_value")
        self.assertIn("http_timeout", config_dict)

    @patch.dict(
        os.environ,
        {
            "PIEDOMAINS_HTTP_TIMEOUT": "25",
            "PIEDOMAINS_MAX_RETRIES": "5",
            "PIEDOMAINS_ALLOW_HOSTS": "intranet.example, 10.0.0.5",
            "PIEDOMAINS_USER_AGENT": "Custom Agent",
        },
    )
    def test_environment_variable_loading(self):
        """Test loading configuration from environment variables."""
        config = Config()

        self.assertEqual(config.get("http_timeout"), 25)
        self.assertEqual(config.get("max_retries"), 5)
        self.assertEqual(config.get("user_agent"), "Custom Agent")
        self.assertEqual(config.get("allow_hosts"), ["intranet.example", "10.0.0.5"])

    @patch.dict(os.environ, {"PIEDOMAINS_HTTP_TIMEOUT": "invalid_number"})
    def test_invalid_environment_variable(self):
        """Test handling of invalid environment variable values."""
        with patch("piedomains.config.logger.warning") as mock_warning:
            config = Config()
            # Should fall back to default value
            self.assertEqual(config.get("http_timeout"), 10)
            # Should log warning
            mock_warning.assert_called()

    def test_global_config_functions(self):
        """Test global configuration functions."""
        # Test get_config returns same instance
        config1 = get_config()
        config2 = get_config()
        self.assertIs(config1, config2)

        # Test set_config
        new_config = Config({"test_global": "test_value"})
        set_config(new_config)
        retrieved_config = get_config()
        self.assertIs(retrieved_config, new_config)
        self.assertEqual(retrieved_config.get("test_global"), "test_value")

        # Test configure function
        configure(test_configure="configure_value", http_timeout=99)
        self.assertEqual(get_config().get("test_configure"), "configure_value")
        self.assertEqual(get_config().get("http_timeout"), 99)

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
        self.assertEqual(get_config().get("screenshot_scale"), 1)

    def test_scale_reaches_the_browser_context(self):
        from piedomains.fetchers import BaseFetcher

        self.assertEqual(BaseFetcher()._context_kwargs()["device_scale_factor"], 1)

    def test_a_raised_scale_is_honoured(self):
        from piedomains.fetchers import BaseFetcher

        config = get_config()
        original = config.get("screenshot_scale")
        try:
            config.set("screenshot_scale", 2)
            self.assertEqual(BaseFetcher()._context_kwargs()["device_scale_factor"], 2)
        finally:
            config.set("screenshot_scale", original)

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
            for key in Config()._config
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
    assert live.fetcher.max_parallel == get_config().get("max_parallel")
    assert archive.fetcher.max_parallel == get_config().get("archive_max_parallel")
    assert explicit.fetcher.max_parallel == 7
