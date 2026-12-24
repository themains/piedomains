"""How an input (a domain or a URL, as the caller typed it) becomes a URL and a domain.

Every module asks here, so the fetcher, the cache and the result rows cannot disagree
about what an input names.

Only the scheme and the host are normalized: the scheme is lower-cased (``https`` when
missing), the host is lower-cased and punycoded, and a default port is dropped. The
path, query and fragment are kept exactly as typed, because a server may treat
``/a//b`` and ``/a/b``, or ``?x=1&&y=2`` and ``?x=1&y=2``, as different pages, and the
fetch must ask for what the caller asked for.

Hand-written on purpose, after comparing the maintained libraries on these cases:
``url-normalize`` and ``w3lib.canonicalize_url`` rewrite the path and query (collapsing
``//``, dropping empty ``&&``, sorting parameters); ``courlan.normalize_url`` also strips
tracking parameters and returns ``""`` on bad input; ``yarl`` drops an empty ``?`` or
``#`` and cannot take a Unicode host without re-encoding the path. The host itself goes
through ``idna`` (UTS #46), the maintained IDNA library.
"""

import ipaddress
import re
from typing import NamedTuple
from urllib.parse import urlsplit, urlunsplit

import idna

_DEFAULT_PORTS = {"http": 80, "https": 443}
# An ASCII host, as DNS serves them. IDNA is stricter: it refuses `my_site.example` and
# `r3---sn-abc.example`, which are names in real use, so only others go to ``idna``.
_ASCII_HOST = re.compile(r"(?=.{1,254}$)[a-z0-9_-]{1,63}(\.[a-z0-9_-]{1,63})*\.?")
_SCHEME = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*")
# A user name and password: everything up to the last `@` before the path.
_USERINFO = re.compile(r"^((?:[a-zA-Z][a-zA-Z0-9+.-]*:(?=/))?/*)[^/?#]*@")


class _Parts(NamedTuple):
    scheme: str
    userinfo: str
    host: str  # normalized; IPv6 in brackets
    port: int | None  # None when absent or the scheme's default
    after_host: str  # path, query and fragment, as typed


def host_key(host: str) -> str:
    """A host as the package compares it: lower-case and punycode.

    Args:
        host: A host name or IP literal (IPv6 with or without brackets).

    Returns:
        str: The normalized host; an IPv6 literal comes back in brackets.

    Raises:
        ValueError: When the host is not a valid name (an empty label, say).
    """
    host = host.strip().lower()
    if ":" in host:  # IPv6, or not a host at all (`a.com:443`)
        ipaddress.IPv6Address(host.strip("[]"))
        return host if host.startswith("[") else f"[{host}]"
    if _ASCII_HOST.fullmatch(host) and "xn--" not in host:  # IPv4 included
        return host
    try:
        return idna.encode(host, uts46=True).decode("ascii")
    except idna.IDNAError as e:
        raise ValueError(f"not a valid host name: {host!r}") from e


def _split(text: str) -> _Parts | None:
    """Parse an input into normalized scheme and host plus everything else as typed.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        _Parts | None: The parts, or None when the input names no valid host, or
        names a scheme that is not fetched (`ftp://files.example`).
    """
    scheme, sep, rest = text.partition("://")
    if sep and scheme.lower() in _DEFAULT_PORTS:
        scheme = scheme.lower()
    elif sep and _SCHEME.fullmatch(scheme):
        return None
    else:  # a bare host, or `host:port/path`
        scheme, rest = "https", text
    try:
        parts = urlsplit(f"{scheme}://{rest}")
        if not parts.hostname:
            return None
        host = host_key(parts.hostname)
        port = parts.port
    except ValueError:
        return None
    # Unencoded, a space in a password also hides it from log redaction.
    if any(c.isspace() for c in parts.netloc):
        return None
    return _Parts(
        scheme=scheme,
        userinfo=parts.netloc.rpartition("@")[0],
        host=host,
        port=None if port == _DEFAULT_PORTS[scheme] else port,
        after_host=rest[len(parts.netloc) :],
    )


def page_url(text: str) -> str:
    """The URL to fetch for an input, which is also the page's identity.

    Spellings of one site agree (`a.com`, `HTTPS://A.com/`, `https://a.com:443/`);
    everything after the host is the caller's own spelling.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The URL, or the input unchanged if it cannot be fetched (a truncated
        IPv6 literal, `./foo/bar`, `ftp://files.example`); see ``is_fetchable``.
    """
    p = _split(text)
    if p is None:
        return text
    netloc = (f"{p.userinfo}@" if p.userinfo else "") + p.host
    if p.port is not None:
        netloc += f":{p.port}"
    # An empty path is `/` in the request either way (RFC 9110 §4.2.3), so
    # `a.com?q=1` and `a.com/?q=1` are one request and get one spelling.
    after = p.after_host if p.after_host.startswith("/") else "/" + p.after_host
    return f"{p.scheme}://{netloc}{after}"


def host_of(text: str) -> str | None:
    """The normalized host an input names, without port, or None if it names none.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str | None: Lower-case, punycode host (``xn--...`` for an IDN); None for
        input that is not an http or https page on a valid host.
    """
    p = _split(text)
    return None if p is None else p.host


def is_fetchable(text: str) -> bool:
    """Whether an input names an http or https page on a valid host.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        bool: False for `https://a..example`, `ftp://files.example`, `./foo/bar`.
    """
    return _split(text) is not None


def without_userinfo(text: str) -> str:
    """An input as it may be logged or printed: no user name or password.

    Args:
        text: A domain or URL, as the caller gave it, valid or not.

    Returns:
        str: The input, with anything before the host's ``@`` removed.
    """
    return _USERINFO.sub(lambda m: m.group(1) or "", text)


def for_log(text: str) -> str:
    """An input as it may be logged or printed: scheme, host and path only.

    The query and fragment are dropped as well as any user name or password: a query
    can carry a session or reset token, and the host and path say which page it was.
    The URL is split by the standard library, not searched for in free text, so this
    is applied where a URL is known to be one.

    Args:
        text: A domain or URL, as the caller gave it, valid or not.

    Returns:
        str: ``scheme://host[:port]/path``, or for an input with no scheme, the input
        up to its query.
    """
    text = without_userinfo(text.strip())
    if "://" not in text:
        # urlsplit would read "user:pw@host" as scheme "user"; with the credentials
        # gone, a query or fragment starts at the first "?" or "#" (RFC 3986 3.4).
        return text.partition("#")[0].partition("?")[0]
    try:
        parts = urlsplit(text)
    except ValueError:  # an unbalanced "[" in the host
        return text.partition("#")[0].partition("?")[0]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def domain_of(text: str) -> str:
    """The host an input names: `paper.example` for `paper.example?lang=en`.

    A non-default port is kept; a user name or password never is.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The normalized host, or the input (without any user name or password)
        if it cannot be fetched.
    """
    p = _split(text)
    if p is None:
        return without_userinfo(text)
    return p.host + (f":{p.port}" if p.port is not None else "")
