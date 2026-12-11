"""How inputs become URLs and domains."""

import pytest

from piedomains.urls import domain_of, page_url


@pytest.mark.parametrize(
    ("given", "domain"),
    [
        ("https://example.com", "example.com"),
        ("http://sub.example.org", "sub.example.org"),
        ("https://example.com/path/to/page", "example.com"),
        ("https://example.com:8080/path", "example.com:8080"),
        ("https://example.com:443/", "example.com"),  # default port dropped
        ("example.com", "example.com"),
        ("Example.COM", "example.com"),
        ("sub.example.com/path", "sub.example.com"),
        ("paper.example?lang=en", "paper.example"),
        ("HTTPS://paper.example/news", "paper.example"),
        ("bücher.de", "xn--bcher-kva.de"),
        ("just-text-no-domain", "just-text-no-domain"),
        ("[::1", "[::1"),  # unparseable: reported as given
    ],
)
def test_domain_of(given, domain):
    assert domain_of(given) == domain


@pytest.mark.parametrize(
    ("given", "url"),
    [
        ("a.example", "https://a.example/"),
        ("HTTPS://paper.example/news", "https://paper.example/news"),
        ("Http://a.example", "http://a.example/"),
        ("a.example?lang=en", "https://a.example/?lang=en"),
        ("[::1", "[::1"),
    ],
)
def test_page_url(given, url):
    assert page_url(given) == url


def test_one_page_has_one_url_and_different_pages_differ():
    same = ["a.example", "https://A.example/", "HTTPS://a.example:443"]
    assert len({page_url(s) for s in same}) == 1
    for one, other in [
        ("http://a.example", "https://a.example"),
        ("a.example/catalog", "a.example/catalog/"),
        ("a.example/#/news", "a.example/#/shop"),
        ("a.example/?page=1", "a.example/?page=2"),
    ]:
        assert page_url(one) != page_url(other), (one, other)
