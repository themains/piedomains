"""How an input (a domain or a URL, as the caller typed it) becomes a URL, a page and a domain.

Every module that needs one of these asks here, so the fetcher, the cache and the
result rows cannot disagree about what an input names.
"""

from urllib.parse import urlsplit, urlunsplit


def with_scheme(url: str) -> str:
    """The URL to fetch for a domain or URL input.

    Schemes are case-insensitive: `HTTPS://a.com` is a URL, not a host named `HTTPS:`.

    Args:
        url: A domain or URL, as the caller gave it.

    Returns:
        str: An http(s) URL with a lower-case scheme.
    """
    scheme, sep, rest = url.partition("://")
    if sep and scheme.lower() in ("http", "https"):
        return f"{scheme.lower()}://{rest}"
    return f"https://{url}"


def page_key(text: str) -> str:
    """The page an input names, as one string: used to dedupe and to name cache files.

    Scheme, path, query and fragment all count: `http` and `https`, `/catalog` and
    `/catalog/`, and `/#/news` and `/#/shop` (client-side routes) can each be
    different pages. Spellings of the same page agree: `a.com`, `https://a.com`
    and `https://A.com/` are one page.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The page's identity.
    """
    try:
        parts = urlsplit(with_scheme(text))
        return urlunsplit(
            (
                parts.scheme.lower(),
                parts.netloc.lower(),
                parts.path or "/",
                parts.query,
                parts.fragment,
            )
        )
    except ValueError:
        # Unparseable (a truncated IPv6 literal): its own page; the fetch reports it.
        return text


def domain_of(text: str) -> str:
    """The host an input names, as written: `paper.example` for `paper.example?lang=en`.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The host (with any port). A scheme-less input with no host, or one that
        cannot be parsed, is returned unchanged.
    """
    try:
        url = with_scheme(text)
        host = urlsplit(url).netloc
    except ValueError:
        # A truncated IPv6 literal: report it as given; its fetch fails on its own
        # rather than aborting its neighbors.
        return text
    # A URL with an empty host (`https://`) has no domain; a bare word is its own.
    return host if host or url != f"https://{text}" else text
