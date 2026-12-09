#!/usr/bin/env python

"""Tests for the file-extension check in URL validation.

Domains on TLDs that look like extensions (``.app``, ``.run``, ``.zip``) were rejected
as executable downloads before any fetch. A bare domain names a site; only a path can
name a file.
"""

import unittest

from piedomains.config import Config
from piedomains.content_validation import ContentValidator


class TestExtensionCheck(unittest.TestCase):
    def setUp(self):
        self.validator = ContentValidator(Config())

    def test_bare_domains_on_extension_like_tlds_are_allowed(self):
        for url in (
            "pornpics.app",
            "https://rabbit.run",
            "https://test.org.zip/",
            "x.dmg",
        ):
            with self.subTest(url=url):
                result = self.validator.validate_url_offline(url)
                self.assertTrue(result.is_safe, result.error_message)

    def test_file_paths_are_still_blocked(self):
        for url in (
            "https://example.com/setup.exe",
            "https://pornpics.app/installer.app",
            "https://example.com/tool.run?x=1",
        ):
            with self.subTest(url=url):
                self.assertFalse(self.validator.validate_url_offline(url).is_safe)

    def test_domain_checking_is_still_available_on_request(self):
        config = Config()
        config.set("validate_domain_extensions", True)
        result = ContentValidator(config).validate_url_offline("pornpics.app")
        self.assertFalse(result.is_safe)


if __name__ == "__main__":
    unittest.main()
