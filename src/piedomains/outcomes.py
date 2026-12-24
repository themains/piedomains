"""Outcome taxonomy and run reporting for batch classification.

Every result row carries a machine-readable ``status``, ``stage`` and
``error_code`` so that failures across a large URL list can be grouped without
string-matching on human messages. :func:`build_report` turns a list of rows
into an aggregate report naming exactly which domains produced nothing.

Example:
    >>> rows = [
    ...     {"domain": "a.com", "category": "news", "confidence": 0.9},
    ...     {"domain": "b.com", "category": None, "error": "boom"},
    ... ]
    >>> rows = [annotate(r) for r in rows]
    >>> report = build_report(rows, run_id="demo")
    >>> report["classified"], report["failed"], report["missing"]
    (1, 1, ['b.com'])
"""

from __future__ import annotations

import re
import socket
import ssl
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

__all__ = [
    "ErrorCode",
    "Stage",
    "Status",
    "annotate",
    "build_report",
    "classify_exception",
    "failure",
]


class Status(StrEnum):
    """Terminal outcome for a single domain."""

    OK = "ok"
    FAILED = "failed"


class Stage(StrEnum):
    """Pipeline stage a domain reached."""

    VALIDATE = "validate"
    FETCH = "fetch"
    PROCESS = "process"
    INFER = "infer"


class ErrorCode(StrEnum):
    """Stable, groupable reason a domain produced no classification.

    These strings are part of the public output contract: they are safe to
    aggregate on and will not change meaning between releases.
    """

    INVALID_DOMAIN = "invalid_domain"
    DNS_ERROR = "dns_error"
    #: Resolved to a loopback, private, link-local or otherwise non-global address.
    #: Verbatim parity with the R sibling, so results from either aggregate together.
    #: Deliberately not retryable: this is a property of a DNS record rather than a
    #: transient condition, and repeated retries are exactly what a rebinding attacker
    #: needs to get a favorable roll.
    PRIVATE_ADDRESS = "private_address"
    CONNECTION_ERROR = "connection_error"
    #: The TLS handshake failed for a reason in the site's setup: an expired,
    #: self-signed or wrong-host certificate, or no protocol or cipher in common.
    #: Not retryable; archive.org may still hold the page. Handshake resets and
    #: other possibly transient SSL failures are ``connection_error`` instead.
    TLS_ERROR = "tls_error"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    ROBOTS_BLOCKED = "robots_blocked"
    CONTENT_TYPE_REJECTED = "content_type_rejected"
    CONTENT_TOO_LARGE = "content_too_large"
    #: Chromium, or a system library it needs, is not installed here. Nothing is wrong
    #: with the page, and every live page in the run has it; the message says what to run.
    BROWSER_MISSING = "browser_missing"
    NO_ARCHIVE_SNAPSHOT = "no_archive_snapshot"
    ARCHIVE_RATE_LIMITED = "archive_rate_limited"
    EMPTY_TEXT = "empty_text"
    MISSING_INPUT_PATH = "missing_input_path"
    MISSING_SCREENSHOT = "missing_screenshot"
    #: The page was fetched, but the model's files could not be found or loaded. Every
    #: fetched page in the run has it.
    MODEL_LOAD_ERROR = "model_load_error"
    #: The loaded model failed on this page.
    MODEL_ERROR = "model_error"
    #: The provider call failed, or its reply named no configured category.
    LLM_ERROR = "llm_error"
    #: An anti-bot challenge or interstitial was served instead of the page.
    BOT_BLOCKED = "bot_blocked"
    #: Fetched and parsed, but too little text to classify honestly.
    THIN_CONTENT = "thin_content"
    #: Umbrella terminal state: we refuse to label this domain. Callers that do
    #: not want to enumerate every cause can branch on this one code.
    CANNOT_CLASSIFY = "cannot_classify"
    UNKNOWN = "unknown"


#: Codes worth retrying — transient network/rate-limit conditions.
RETRYABLE: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.DNS_ERROR,
        ErrorCode.CONNECTION_ERROR,
        ErrorCode.TIMEOUT,
        ErrorCode.HTTP_ERROR,
        ErrorCode.ARCHIVE_RATE_LIMITED,
        # Worth another attempt from a different IP, or via the archive.
        ErrorCode.BOT_BLOCKED,
    }
)


#: Message fragments that name a TLS failure inherent to the site's setup: a
#: certificate that fails verification, or no protocol or cipher in common.
#: Specific enough not to match a hostname or URL in an unrelated message.
_TLS_MARKERS: tuple[str, ...] = (
    "certificate_verify_failed",
    "certificate verify failed",
    "net::err_cert_",
    "net::err_ssl_version_or_cipher_mismatch",
    "net::err_ssl_unrecognized_name_alert",
    "net::err_bad_ssl_client_auth_cert",
    # The client and server share no protocol version or cipher. Python's ssl names
    # these by OpenSSL reason; Chromium's equivalent is the version_or_cipher marker.
    "no_shared_cipher",
    "tlsv1_alert_protocol_version",
    "unsupported_protocol",
    "no_protocols_available",
)

#: URLs in an error message. A path that spells an error name
#: (`/docs/certificate_verify_failed`) must not decide the code.
# URLs and request paths in a message name the page, not the failure: a path
# ending /certificate_verify_failed must not read as a TLS error. requests prints
# the path without a scheme ("with url: /path"); JSON quotes the URL. An
# apostrophe is part of a path (/O'Reilly/), so only a double quote ends one.
_URL = re.compile(r"\b(?:https?|wss?)://[^\s\"<>]+|\burl: /\S*")
_HTTP_STATUS = re.compile(r"\b(?:status|http)(?: code)?:? [1-5]\d\d\b")

#: TLS failures that are often transient (a reset or a middlebox mid-handshake),
#: kept retryable rather than frozen into a permanent verdict.
_TRANSIENT_TLS_MARKERS: tuple[str, ...] = (
    "net::err_ssl_protocol_error",
    "eof occurred in violation of protocol",
    "unexpected_eof_while_reading",
)

#: Chromium network error names, lowercased, from
#: https://source.chromium.org/chromium/chromium/src/+/main:net/base/net_error_list.h
_CHROMIUM_NET_ERRORS: dict[str, ErrorCode] = {
    "net::err_name_not_resolved": ErrorCode.DNS_ERROR,
    "net::err_name_resolution_failed": ErrorCode.DNS_ERROR,
    "net::err_address_unreachable": ErrorCode.CONNECTION_ERROR,
    "net::err_internet_disconnected": ErrorCode.CONNECTION_ERROR,
    # Servers that close an HTTP/2 stream mid-response; several bank sites
    # behind CDNs do this to headless browsers. Transient or not, it is a
    # failed connection rather than an unknown.
    "net::err_http2_protocol_error": ErrorCode.CONNECTION_ERROR,
    "net::err_empty_response": ErrorCode.CONNECTION_ERROR,
    "net::err_timed_out": ErrorCode.TIMEOUT,
}


def _is_ssl_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an SSL error from the stdlib or an HTTP library's wrapper.

    requests and httpx define their own ``SSLError`` classes, not subclasses of
    :class:`ssl.SSLError`, so match on the class name across the MRO.

    Args:
        exc: The exception to test.

    Returns:
        bool: True for an SSL error of any origin.
    """
    return isinstance(exc, ssl.SSLError) or any(
        cls.__name__ == "SSLError" for cls in type(exc).__mro__
    )


def classify_exception(exc: BaseException) -> ErrorCode:
    """Map an exception to a stable :class:`ErrorCode`.

    Matching is done on exception type where possible and on message text only
    as a fallback, so that swapping HTTP or browser libraries does not silently
    reclassify failures.

    Args:
        exc: The exception raised while handling a domain.

    Returns:
        ErrorCode: The best-matching code, or ``UNKNOWN``.
    """
    if isinstance(exc, TimeoutError):
        return ErrorCode.TIMEOUT
    if isinstance(exc, socket.gaierror):
        return ErrorCode.DNS_ERROR
    if isinstance(exc, ConnectionError):
        return ErrorCode.CONNECTION_ERROR
    if isinstance(exc, FileNotFoundError):
        return ErrorCode.MISSING_INPUT_PATH

    # httpx and requests attach the response; its status is the fact, and their
    # messages put it beside URLs that are stripped below.
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 429:
        return ErrorCode.ARCHIVE_RATE_LIMITED
    if isinstance(status, int) and 100 <= status < 600 and not 200 <= status < 300:
        return ErrorCode.HTTP_ERROR

    name = type(exc).__name__.lower()
    text = _URL.sub(" ", f"{name} {exc}".lower())

    # Chromium names network failures net::ERR_*; Playwright passes them through
    # in the message. Only names whose meaning is unambiguous, and ahead of the
    # text rules, because the failing URL can contain anything.
    for marker, code in _CHROMIUM_NET_ERRORS.items():
        if marker in text:
            return code
    # Every browser context refuses downloads, and Chromium then aborts the
    # navigation with this message: the URL served a file, not a page.
    if "download is starting" in text:
        return ErrorCode.CONTENT_TYPE_REJECTED

    # Checked before the generic text rules: requests reports a certificate
    # failure as "HTTPSConnectionPool(...) (Caused by SSLError(...))", which
    # the "connection" rule below would otherwise claim.
    if any(m in text for m in _TRANSIENT_TLS_MARKERS) or isinstance(
        exc, ssl.SSLEOFError
    ):
        return ErrorCode.CONNECTION_ERROR
    if "timed out" in text and _is_ssl_error(exc):
        return ErrorCode.TIMEOUT
    if any(m in text for m in _TLS_MARKERS) or isinstance(
        exc, ssl.SSLCertVerificationError
    ):
        return ErrorCode.TLS_ERROR
    # Any other SSL failure says nothing about whether it will recur.
    if _is_ssl_error(exc):
        return ErrorCode.CONNECTION_ERROR
    if "timeout" in text:
        return ErrorCode.TIMEOUT
    if "name or service not known" in text or "nodename nor servname" in text:
        return ErrorCode.DNS_ERROR
    if "robots" in text:
        return ErrorCode.ROBOTS_BLOCKED
    if "429" in text or "rate limit" in text:
        return ErrorCode.ARCHIVE_RATE_LIMITED
    if "no snapshot" in text or "no archive" in text or "no memento" in text:
        return ErrorCode.NO_ARCHIVE_SNAPSHOT
    if "connection" in text:
        return ErrorCode.CONNECTION_ERROR
    if _HTTP_STATUS.search(text):
        return ErrorCode.HTTP_ERROR
    return ErrorCode.UNKNOWN


def failure(
    code: ErrorCode,
    stage: Stage,
    message: str,
    **extra: Any,
) -> dict[str, Any]:
    """Build the annotation fields describing a failed domain.

    Args:
        code: The stable reason the domain failed.
        stage: The pipeline stage it failed in.
        message: Human-readable detail, kept alongside the code.
        **extra: Additional fields merged into the result.

    Returns:
        dict[str, Any]: Fields to merge into the result row.
    """
    return {
        "status": Status.FAILED.value,
        "stage": stage.value,
        "error_code": code.value,
        "error": message,
        "retryable": code in RETRYABLE,
        **extra,
    }


def annotate(row: dict[str, Any], *, stage: Stage = Stage.INFER) -> dict[str, Any]:
    """Ensure a result row carries the outcome fields, inferring them if absent.

    Rows produced before annotation was threaded through a code path still get
    a coherent ``status``/``stage``/``error_code`` so the report is never
    partially populated.

    Args:
        row: A result row, mutated in place and returned.
        stage: Stage to attribute an un-annotated failure to.

    Returns:
        dict[str, Any]: The same row, with outcome fields filled in.
    """
    if row.get("status") is None:
        succeeded = row.get("category") is not None and not row.get("error")
        row["status"] = Status.OK.value if succeeded else Status.FAILED.value

    if row["status"] == Status.OK.value:
        row.setdefault("stage", Stage.INFER.value)
        row.setdefault("error_code", None)
        row.setdefault("retryable", False)
        return row

    row.setdefault("stage", stage.value)
    if row.get("error_code") is None:
        row["error_code"] = ErrorCode.UNKNOWN.value
    try:
        row.setdefault("retryable", ErrorCode(row["error_code"]) in RETRYABLE)
    except ValueError:
        row.setdefault("retryable", False)
    return row


def commoncrawl_counts(rows: list[dict]) -> dict[str, int]:
    """Count archive outcomes per input, including duplicate inputs.

    Args:
        rows: Collection entries or classification results.

    Returns:
        dict[str, int]: Counts for inputs with a Common Crawl outcome.
    """
    return dict(
        Counter(status for row in rows if (status := row.get("commoncrawl_status")))
    )


def build_report(
    rows: list[dict[str, Any]],
    *,
    run_id: str,
    started_at: datetime | None = None,
    finished_at: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate annotated rows into a run report.

    Args:
        rows: Result rows, ideally already passed through :func:`annotate`.
        run_id: Identifier correlating the report with the log stream.
        started_at: When the run began.
        finished_at: When the run ended; defaults to now.

    Returns:
        dict[str, Any]: Counts by reason, stage and content source, plus the
        domains that produced no classification.
    """
    finished = finished_at or datetime.now(UTC)
    by_reason: dict[str, int] = {}
    by_stage: dict[str, int] = {}
    by_source: dict[str, int] = {}
    missing: list[str] = []

    for row in rows:
        annotate(row)
        if row["status"] == Status.OK.value:
            # Only successful rows have provenance worth counting; a row that
            # produced nothing came from nowhere.
            source = row.get("source") or "live"
            by_source[source] = by_source.get(source, 0) + 1
            continue
        code = row.get("error_code") or ErrorCode.UNKNOWN.value
        by_reason[code] = by_reason.get(code, 0) + 1
        stage = row.get("stage") or Stage.INFER.value
        by_stage[stage] = by_stage.get(stage, 0) + 1
        # The input as given: two pages of one site are two inputs.
        missing.append(row.get("url") or row.get("domain") or "")

    failed = len(missing)
    report: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started_at.isoformat() if started_at else None,
        "finished_at": finished.isoformat(),
        "elapsed_ms": (
            int((finished - started_at).total_seconds() * 1000) if started_at else None
        ),
        "total": len(rows),
        "classified": len(rows) - failed,
        "failed": failed,
        "by_reason": dict(sorted(by_reason.items(), key=lambda kv: -kv[1])),
        "by_stage": dict(sorted(by_stage.items(), key=lambda kv: -kv[1])),
        "commoncrawl": commoncrawl_counts(rows),
        "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
        "missing": missing,
    }
    return report
