"""Refuse what is not a web page: before the request from the URL, after it from the response.

There is no separate request to look first. A preflight HEAD went out unproxied,
blocked the event loop, and asked the server a question the browser's own response
answers. Downloads cannot happen either way: every browser context sets
``accept_downloads=False``, so Chromium aborts one with "Download is starting"
(``content_type_rejected``, via :func:`piedomains.outcomes.classify_exception`).
What loads as a page but is not one (JSON, an image) is refused here from the
navigation response.
"""

import re
from collections.abc import Mapping
from urllib.parse import urlsplit

from .config import Config
from .outcomes import ErrorCode


def url_refusal(url: str, config: Config) -> str | None:
    """Why a URL is refused before any request is made, if it is.

    Only the path can name a download: a bare domain names a site, and
    ``pornpics.app`` or ``rabbit.run`` end in real TLDs that match extensions.

    Args:
        url: The URL about to be fetched.
        config: Settings holding the blocked extensions and URL patterns.

    Returns:
        str | None: The reason, or None when the URL may be fetched.
    """
    if not config.get("enable_content_validation", True):
        return None
    path = urlsplit(url if "://" in url else f"https://{url}").path.lower()
    for ext in config.get("blocked_extensions", []):
        if path.endswith(ext.lower()):
            return f"the path names a {ext} file, not a web page"
    for pattern in config.get("suspicious_url_patterns", []):
        if re.match(pattern, url, re.IGNORECASE):
            return f"the URL looks like a download ({pattern})"
    return None


def response_refusal(
    headers: Mapping[str, str], config: Config
) -> tuple[ErrorCode, str] | None:
    """Why a loaded response is refused, if it is.

    Args:
        headers: The navigation response's headers, names lower-cased (as
            Playwright's ``Response.headers`` gives them).
        config: Settings holding the allowed types and the size limit.

    Returns:
        tuple[ErrorCode, str] | None: The code and reason, or None when the
        response is a page to read.
    """
    if not config.get("enable_content_validation", True):
        return None
    content_type = headers.get("content-type", "").split(";")[0].strip().lower()
    allowed = [t.lower() for t in config.get("allowed_content_types", [])]
    # No Content-Type is common on small sites; the browser sniffs it as HTML.
    if content_type and content_type not in allowed:
        return (
            ErrorCode.CONTENT_TYPE_REJECTED,
            f"served {content_type}, not a web page",
        )
    limit = int(config.get("max_page_bytes", 5 * 1024 * 1024))
    length = headers.get("content-length", "")
    if length.isdigit() and int(length) > limit:
        return (
            ErrorCode.CONTENT_TOO_LARGE,
            f"page is {int(length):,} bytes, over the {limit:,}-byte limit",
        )
    return None
