"""How an input (a domain or a URL, as the caller typed it) becomes a URL and a domain.

Every module asks here, so the fetcher, the cache and the result rows cannot disagree
about what an input names. Normalization is url-normalize's: a missing scheme becomes
``https``, scheme and host are lower-cased, a default port is dropped, an empty path
becomes ``/`` and an international host is punycoded. Query and fragment are kept as
given, since either can name a different page (``?page=2``, ``/#/news``).
"""

from urllib.parse import urlsplit

from url_normalize import url_normalize


def page_url(text: str) -> str:
    """The URL to fetch for an input, which is also the page's identity.

    Spellings of one page agree (`a.com`, `HTTPS://A.com/`, `https://a.com:443`), and
    different pages stay apart (`http` and `https`, `/catalog` and `/catalog/`).

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The normalized URL, or the input unchanged if it cannot be parsed (a
        truncated IPv6 literal); its fetch then fails on its own.
    """
    try:
        return url_normalize(text, default_scheme="https") or text
    except ValueError:
        return text


def domain_of(text: str) -> str:
    """The host an input names: `paper.example` for `paper.example?lang=en`.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The normalized host (with a non-default port), or the input unchanged
        if it cannot be parsed.
    """
    try:
        return urlsplit(page_url(text)).netloc or text
    except ValueError:
        return text
