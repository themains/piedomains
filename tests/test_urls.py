"""How inputs become URLs and domains: scheme and host normalized, the rest as typed."""

import pytest

from piedomains.urls import domain_of, host_key, page_url


@pytest.mark.parametrize(
    ("given", "url"),
    [
        ("a.example", "https://a.example/"),
        ("HTTPS://A.Example:443/P?Q#F", "https://a.example/P?Q#F"),
        ("Http://a.example", "http://a.example/"),
        ("a.example?lang=en", "https://a.example/?lang=en"),
        ("bücher.example/Straße", "https://xn--bcher-kva.example/Straße"),
        # a single-label host; split so the link checker does not try to fetch it
        ("printer:8080/x", "https://" + "printer:8080/x"),
        ("user:pw@a.example/x", "https://user:pw@a.example/x"),
        # everything after the host is the caller's own spelling
        ("a.example/a//b", "https://a.example/a//b"),
        ("a.example/?x=1&&y=2", "https://a.example/?x=1&&y=2"),
        ("a.example/?", "https://a.example/?"),
        ("a.example/#", "https://a.example/#"),
        ("a.example/a/../b", "https://a.example/a/../b"),
        ("a.example./", "https://a.example./"),
        # names no valid host: returned as typed, and fails on its own
        ("[::1", "[::1"),
        ("./foo/bar", "./foo/bar"),
    ],
)
def test_page_url(given, url):
    assert page_url(given) == url


@pytest.mark.parametrize(
    ("given", "domain"),
    [
        ("https://example.com", "example.com"),
        ("https://example.com/path/to/page", "example.com"),
        ("https://example.com:8080/path", "example.com:8080"),
        ("https://example.com:443/", "example.com"),
        ("Example.COM", "example.com"),
        ("paper.example?lang=en", "paper.example"),
        ("bücher.example", "xn--bcher-kva.example"),
        ("user:pw@a.example/x", "a.example"),
        ("http://[::1]:8080/", "[::1]:8080"),
        ("just-text-no-domain", "just-text-no-domain"),
        ("[::1", "[::1"),
    ],
)
def test_domain_of(given, domain):
    assert domain_of(given) == domain


def test_one_site_has_one_url_and_different_pages_differ():
    same = ["a.example", "https://A.example/", "HTTPS://a.example:443"]
    assert len({page_url(s) for s in same}) == 1
    for one, other in [
        ("http://a.example", "https://a.example"),
        ("a.example/catalog", "a.example/catalog/"),
        ("a.example/#/news", "a.example/#/shop"),
        ("a.example/a//b", "a.example/a/b"),
        ("a.example/?x=1&&y=2", "a.example/?x=1&y=2"),
    ]:
        assert page_url(one) != page_url(other), (one, other)


def test_host_key():
    assert host_key("Bücher.EXAMPLE") == "xn--bcher-kva.example"
    assert host_key("::1") == "[::1]"
    assert host_key("10.0.0.5") == "10.0.0.5"
    with pytest.raises(ValueError, match="not a valid host name"):
        host_key("a..example")


def test_an_input_with_no_valid_host_cannot_name_a_cache_path(tmp_path):
    from piedomains import DataCollector

    collector = DataCollector(cache_dir=str(tmp_path))
    for given in ["./foo/bar", "..", ".", "../etc"]:
        stem = collector._cache_stem(given)
        assert stem.startswith("invalid_"), (given, stem)


def test_an_allowed_host_matches_however_it_was_spelled():
    from piedomains.config import configure, get_config
    from piedomains.fetchers import PlaywrightFetcher

    original = get_config().get("allow_hosts")
    configure(allow_hosts=["Bücher.example", "::1"])
    try:
        guard = PlaywrightFetcher()._address_guard()
    finally:
        configure(allow_hosts=original)
    assert {"xn--bcher-kva.example", "::1"} <= guard.allow_hosts


def test_the_archive_is_asked_for_the_url_as_typed():
    import asyncio
    from unittest.mock import patch

    from piedomains.fetchers import ArchiveFetcher

    asked = []

    def fetch_html(self, url):
        asked.append(url)
        return None, "", "no capture"

    with patch.object(ArchiveFetcher, "_fetch_html", fetch_html):
        asyncio.run(ArchiveFetcher("20260101").fetch_single("a.example/a//b"))
    assert asked == ["https://a.example/a//b"]
