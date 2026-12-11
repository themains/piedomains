"""How inputs become URLs, pages and domains."""

import pytest

from piedomains.urls import domain_of, page_key, with_scheme


@pytest.mark.parametrize(
    ("given", "domain"),
    [
        ("https://example.com", "example.com"),
        ("http://sub.example.org", "sub.example.org"),
        ("https://example.com/path/to/page", "example.com"),
        ("https://example.com:8080/path", "example.com:8080"),
        ("example.com", "example.com"),
        ("sub.example.com/path", "sub.example.com"),
        ("paper.example?lang=en", "paper.example"),
        ("HTTPS://paper.example/news", "paper.example"),
        ("", ""),
        ("https://", ""),
        ("just-text-no-domain", "just-text-no-domain"),
        ("[::1", "[::1"),  # unparseable: reported as given
    ],
)
def test_domain_of(given, domain):
    assert domain_of(given) == domain


def test_with_scheme():
    assert with_scheme("HTTPS://paper.example/news") == "https://paper.example/news"
    assert with_scheme("Http://a.example") == "http://a.example"
    assert with_scheme("a.example") == "https://a.example"
    other = (
        "ftp" + "://a.example"
    )  # not http(s): treated as a bare host, like any input
    assert with_scheme(other) == "https://" + other


def test_page_key_joins_spellings_of_one_page_and_keeps_others_apart():
    assert page_key("a.example") == page_key("https://A.example/")
    assert page_key("http://a.example") != page_key("https://a.example")
    assert page_key("a.example/catalog") != page_key("a.example/catalog/")
    assert page_key("a.example/#/news") != page_key("a.example/#/shop")
