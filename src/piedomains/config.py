"""Settings: one typed field per setting.

Each is read from a ``PIEDOMAINS_<NAME>`` environment variable and changed in code with
:func:`configure`. Built on pydantic-settings, so a misspelled setting name or a value of the wrong type
raises instead of silently falling back to a default, and every default lives here
rather than at each call site.
"""

import re
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from .urls import host_key


def _default_user_agent() -> str:
    """Build the identifying user-agent.

    Returns:
        str: Product token, version and a contact URL an operator can use to ask us to
        stop.
    """
    try:
        from importlib.metadata import version

        installed = version("piedomains")
    except Exception:
        installed = "0"
    # Dev installs carry a long local suffix; the release part is what identifies us.
    installed = installed.split("+")[0].split(".post")[0]
    return f"piedomains/{installed} (+https://github.com/themains/piedomains)"


class Config(BaseSettings):
    """Every piedomains setting, with its default.

    Each can be set as an environment variable, ``PIEDOMAINS_`` plus the name in upper
    case (``PIEDOMAINS_ARCHIVE_FALLBACK=false``); lists and dicts take JSON, except
    ``allow_hosts``, which takes a comma-separated list.
    """

    model_config = SettingsConfigDict(
        env_prefix="PIEDOMAINS_",
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )

    # Network timeouts, seconds.
    http_timeout: Annotated[float, Field(gt=0)] = 10

    # Playwright settings.
    playwright_timeout: Annotated[int, Field(gt=0)] = 30000  # milliseconds
    playwright_headless: bool = True
    playwright_viewport: dict[str, int] = {"width": 1280, "height": 1024}
    # Device pixel ratio for screenshots. 1 because the image model reads
    # 224px: capturing 4x the pixels only to discard them would quadruple
    # every cached file and risk train/serve skew against a corpus captured
    # at 1x. Raise it when the screenshot is the deliverable rather than
    # model input.
    screenshot_scale: Annotated[float, Field(gt=0)] = 1
    # Wait for the DOM, settle briefly, then race a capped network-quiet
    # window. `networkidle` alone loses whole sites (see fetch/live.py).
    settle_ms: Annotated[int, Field(ge=0)] = 1500
    network_quiet_ms: Annotated[int, Field(ge=0)] = 3000
    # Answer cookie and consent pop-ups (rejecting where possible) and drop notices
    # that cannot be answered, so neither covers the screenshot nor becomes the text.
    # See fetch/consent.py. Off gives the page exactly as a first visit shows it.
    dismiss_consent: bool = True
    # The most a fetch waits for a pop-up already found to be answered. A page with no
    # pop-up waits nothing.
    consent_timeout_ms: Annotated[int, Field(ge=0)] = 5000

    # Minimum usable tokens before a label is meaningful.
    min_tokens: Annotated[int, Field(ge=0)] = 30
    # Tokens the text model reads; it was trained at this length.
    text_max_length: Annotated[int, Field(gt=0)] = 256
    # A local model directory or Hub repo id; empty means the published model.
    text_model: str = ""
    image_model: str = ""
    # Which version of it: a Hub commit, tag or branch ("main" is the newest). Empty
    # means the commit this release was tested with, or the newest of another model.
    text_revision: str = ""
    image_revision: str = ""
    # Probability floor for the `categories` list. The label set is not mutually
    # exclusive -- `shopping` says what a site does and `automobile` says what it is
    # about, and a car dealership is both -- so the argmax alone throws away a true
    # answer on genuinely ambiguous sites. Emitting every label above this floor
    # raises the chance of covering the right one from 79.7% to 86.6% on held-out
    # data, at 1.35 labels per domain: 65% still get exactly one.
    #
    # 0.05 would reach 90.1% but at 1.86 labels each, which is mostly noise.
    multilabel_threshold: Annotated[float, Field(ge=0, le=1)] = 0.10
    # Measured across 188 cached homepages, both through the minimal cleaner:
    #
    #   legacy       median 1,349 tokens, 0/188 under the floor
    #   trafilatura  median   251 tokens, 1/188 under the floor
    #
    # trafilatura keeps ~29% of the words and costs one page. What it removes is
    # boilerplate, and that matters much more now that term frequency survives
    # cleaning: on deadspin.com the legacy extractor yields 264 gambling tokens
    # (7.2% of the page) against trafilatura's 7 (1.1%). Under the old deduplicating
    # cleaner both collapsed to one; with frequency restored, 264 would dominate --
    # which is how a sports site came to be classified `gamble` at 0.98.
    #
    # It also fits the model. At max_length=256 legacy's extra ~1,100 words are
    # truncated away regardless, and truncation keeps the *first* 256 tokens: nav,
    # header and cookie banners. trafilatura's median fits with nothing dropped.
    extractor: Literal["trafilatura", "legacy"] = "trafilatura"
    # Drop tokens that are entirely punctuation. Off, because measurement said so:
    # trained both ways on otherwise identical corpora, dropping them lowered Curlie
    # agreement 0.543 -> 0.523 and held-out macro-F1 0.7267 -> 0.7134. Structural
    # punctuation carries signal about page type. Flipping this requires a retrain --
    # the model is fitted to whichever form it saw.
    strip_punctuation: bool = False
    # Minimal extracts, collapses whitespace and lowercases, and nothing else. Legacy
    # is what shipped through v0.11.0: it deduplicated tokens twice, sorted them
    # alphabetically and stripped every non-ASCII character, so the model saw an
    # alphabetised set of words with no term frequency, no order and no non-Latin
    # script -- 73% of words discarded across 14 real pages. Harmless for the 2022
    # bag-of-embeddings model, actively wrong for a contextual multilingual encoder.
    # Kept so v0.11.0 stays reproducible.
    text_cleaning: Literal["minimal", "legacy"] = "minimal"
    # Legacy-only. Keep only words in NLTK's `words` corpus. Off, because it discards
    # 39.8% of tokens on *English* pages -- it is a Webster's-era list with
    # no brand names and no inflected forms, so bbc.com loses `america`,
    # `american`, `accuses` and `acclaimed` along with `afrique`. It also
    # made the model multilingual in name only. Kept as a flag so v0.8.0's
    # numbers can be reproduced.
    filter_non_english: bool = False

    # Parallel processing.
    max_parallel: Annotated[int, Field(ge=1)] = 4

    # Live-path politeness. The archive path has had rate limits since it was
    # written; the live path had none.
    obey_robots: bool = True
    crawl_delay: Annotated[float, Field(ge=0)] = 1.0
    max_crawl_delay: Annotated[float, Field(ge=0)] = 30.0
    max_concurrent_fetches: Annotated[int, Field(ge=1)] = 8

    # Refuse destinations that are not on the public internet. The flag exists
    # because classifying an intranet corpus is a real need, and a documented
    # switch beats someone monkeypatching the module.
    check_addresses: bool = True
    allow_hosts: Annotated[list[str], NoDecode] = []
    address_cache_ttl: Annotated[float, Field(ge=0)] = 300.0
    dns_timeout: Annotated[float, Field(gt=0)] = 5.0
    # Route the browser, robots.txt and archive.org through an egress proxy, e.g. Stripe's
    # Smokescreen (https://github.com/stripe/smokescreen). This is the only thing that
    # closes the redirect and DNS-rebinding gaps the in-process address check cannot:
    # the browser issues a fresh CONNECT for every hop and every subresource, so the
    # proxy re-checks each one against its own ACL. Empty means direct.
    proxy_server: str = ""

    # Archive.org. Rate limiting, retries and backoff are handled by the wayback
    # session rather than hand-rolled sleeps.
    archive_max_parallel: Annotated[int, Field(ge=1)] = 2  # Concurrent snapshot fetches
    # How far from the target date to search.
    archive_window_days: Annotated[int, Field(ge=0)] = 365
    # CDX calls per second. wayback 0.5.1 set its own default to 24 a minute "to
    # match the actual hard limits now set on Wayback Machine servers".
    archive_search_rate: Annotated[float, Field(gt=0)] = 0.4
    archive_memento_rate: Annotated[float, Field(gt=0)] = (
        4  # Memento (content) calls per second
    )
    # Seconds per archive.org request. Playback of a large capture routinely
    # outlasts http_timeout, so it has its own.
    archive_timeout: Annotated[float, Field(gt=0)] = 60
    archive_retries: Annotated[int, Field(ge=0)] = 3  # Retries before giving up
    archive_backoff: Annotated[float, Field(ge=0)] = (
        2  # Exponential backoff base, seconds
    )
    archive_render_settle_ms: Annotated[int, Field(ge=0)] = (
        1500  # Settle before a screenshot
    )
    archive_screenshot_timeout: Annotated[int, Field(gt=0)] = (
        15000  # Screenshot timeout, ms
    )
    # Recover bot-walled pages from archive.org. DataDome and Cloudflare
    # fingerprint headless Chromium itself, so this is the only way to get
    # those pages without evading anyone.
    archive_fallback: bool = True
    # Seconds archive.org may stay unavailable, without a single answer, before a
    # batch stops asking it. It refuses connections in stretches of about a
    # minute, so a batch pauses and asks about the same domain again instead of
    # losing every domain in the stretch.
    archive_unavailable_wait: Annotated[float, Field(ge=0)] = 600
    # How stale a capture may be and still stand in for the live page.
    # Corpus builds can widen this; the live API should not.
    archive_max_age_days: Annotated[int, Field(ge=0)] = 365
    # Then try Common Crawl (text only), including for pages robots.txt keeps us from:
    # Common Crawl's crawler obeys robots.txt itself, so what it holds it was allowed
    # to take.
    commoncrawl_fallback: bool = True
    # How many of the newest crawls to search for a domain's homepage.
    commoncrawl_crawls: Annotated[int, Field(ge=1)] = 3
    # Longest one lookup may take, seconds. cdx-toolkit backs off on Common Crawl's
    # "slow down" answers without a limit; past this the domain is given up on.
    commoncrawl_timeout: Annotated[float, Field(gt=0)] = 120.0
    # Lookups in a row that may time out before Common Crawl is not asked again for an
    # hour. One slow answer is one domain's problem; a run of them means the index
    # server is overloaded, and waiting on it would stall the batch.
    commoncrawl_max_timeouts: Annotated[int, Field(ge=1)] = 3
    # Seconds Common Crawl is not asked after those timeouts, in this process.
    commoncrawl_timeout_pause: Annotated[float, Field(ge=0)] = 3600.0
    # Seconds Common Crawl is not asked after it refuses us (403), in any process. Its
    # FAQ: "If your IP is temporarily blocked, please wait 24 hours before trying
    # again." The FAQ does not name the status a block returns; 403 is what its
    # rate limiting answers. 0 ignores refusals, including one already recorded.
    commoncrawl_block_pause: Annotated[float, Field(ge=0)] = 24 * 3600.0

    # Resource types the browser does not load.
    block_resources: list[str] = ["media", "video", "font", "websocket", "manifest"]

    # Identify ourselves and give operators a way to ask us to stop. The previous
    # value impersonated Chrome on macOS, which is dishonest, contradicts this
    # project's stated no-evasion position in fetch/blocking.py, and does not even work:
    # DataDome and Cloudflare fingerprint TLS and HTTP/2, not the UA string.
    # The version comes from the installed metadata, not a literal. A hardcoded
    # "0.13" here would be wrong the moment anything else ships, and a crawler whose
    # UA misstates its version is worse than one that omits it.
    user_agent: str = Field(default_factory=_default_user_agent)

    # Refuse URLs and responses that are not web pages (fetch/content_checks.py).
    enable_content_validation: bool = True
    allowed_content_types: list[str] = [
        "text/html",
        "application/xhtml+xml",
        "application/xml",
        "text/xml",
        "text/plain",
    ]
    # File downloads in URL paths, not domain extensions: "site.com/malware.exe" is
    # blocked, "cnn.com" is not.
    blocked_extensions: list[str] = [
        ".exe",
        ".msi",
        ".scr",
        ".bat",
        ".cmd",
        ".com",
        ".pif",
        ".vbs",
        ".jar",
        ".app",
        ".dmg",
        ".pkg",
        ".deb",
        ".rpm",
        ".run",
        ".bin",
        ".elf",
        ".so",
        ".dll",
        ".dylib",
    ]
    # Patterns that mark a URL as a download rather than a page.
    suspicious_url_patterns: list[str] = [
        r".*\/[^\/]*\.(exe|msi|scr|bat|cmd|pif|vbs|jar)(\?.*)?$",
        r".*\/download\/.*\.(zip|rar|7z|tar\.gz|tgz)(\?.*)?$",
        r".*\/attachment\/.*",
        r".*[?&](download|attachment)=.*",
    ]
    # A page larger than this is refused (content_too_large).
    max_page_bytes: Annotated[int, Field(gt=0)] = 5 * 1024 * 1024

    @field_validator("playwright_viewport")
    @classmethod
    def _check_viewport(cls, value: dict[str, int]) -> dict[str, int]:
        """Require exactly a positive width and height, which is what Chromium takes.

        Args:
            value: The viewport.

        Returns:
            dict[str, int]: The viewport, unchanged.

        Raises:
            ValueError: If a side is missing, unknown or below 1.
        """
        if set(value) != {"width", "height"} or min(value.values()) < 1:
            raise ValueError("must be {'width': W, 'height': H}, both at least 1")
        return value

    @field_validator("suspicious_url_patterns")
    @classmethod
    def _check_patterns(cls, value: list[str]) -> list[str]:
        """Refuse a pattern that does not compile, rather than fail on the first URL.

        Args:
            value: Regular expressions.

        Returns:
            list[str]: The patterns, unchanged.

        Raises:
            ValueError: If one is not a valid regular expression.
        """
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as e:
                raise ValueError(f"{pattern!r} is not a valid pattern: {e}") from e
        return value

    @field_validator("allow_hosts", mode="before")
    @classmethod
    def _split_hosts(cls, value: Any) -> Any:
        """Read ``PIEDOMAINS_ALLOW_HOSTS=a.internal,b.internal`` as a list.

        Args:
            value: A comma-separated string, or already a list.

        Returns:
            Any: The list of hosts, blanks dropped.
        """
        if isinstance(value, str):
            return [h.strip() for h in value.split(",") if h.strip()]
        return value

    @field_validator("allow_hosts")
    @classmethod
    def _valid_hosts(cls, value: list[str]) -> list[str]:
        """Refuse a name that is no host, which would fail every page's address check.

        Args:
            value: Host names or IP addresses.

        Returns:
            list[str]: The hosts, unchanged. An invalid one raises ``ValueError``.
        """
        for host in value:
            host_key(host)
        return value


_global_config: Config | None = None


def get_config() -> Config:
    """The settings in effect, read from the environment on first use.

    Returns:
        Config: The global settings.
    """
    global _global_config
    if _global_config is None:
        _global_config = Config()
    return _global_config


def set_config(config: Config) -> None:
    """Replace the settings in effect.

    Args:
        config: The settings to use from now on.
    """
    global _global_config
    _global_config = config


def configure(**settings: Any) -> None:
    """Change settings in effect, by name: all of them, or none if one is invalid.

    Args:
        **settings: Setting names and their new values.

    Raises:
        ValueError: When a name is not a setting or a value is invalid.
    """
    config = get_config()
    unknown = sorted(set(settings) - set(Config.model_fields))
    if unknown:
        raise ValueError(f"not a piedomains setting: {', '.join(unknown)}")
    # Validated on a copy first, so a bad value leaves the settings as they were.
    trial = config.model_copy()
    for name, value in settings.items():
        setattr(trial, name, value)
    for name in settings:
        setattr(config, name, getattr(trial, name))
