"""Experimental US government homepage scoring, independent of topic prediction."""

import gzip
import json
import math
import re
from collections import Counter
from functools import cache
from importlib.resources import files
from itertools import pairwise
from typing import TypedDict

import lxml.etree as etree
from lxml import html

WORD_PATTERN = r"(?u)\b[a-zA-Z]{2,}\b"
_LINK = re.compile(r"https?[:/]|www\.|@|\.[a-z]{2,}\b|\.gov\b", re.IGNORECASE)
_ERROR = re.compile(
    r"domain (?:is )?for sale|buy this domain|verify you are human|"
    r"checking your browser|attention required! \| cloudflare|website is for sale|"
    r"access denied.{0,30}request",
    re.IGNORECASE,
)


class GovernmentScore(TypedDict):
    """A linear model margin, the review cutoff and whether the page meets it."""

    margin: float
    threshold: float
    flag: bool


def clean_text(text: str) -> str:
    """Apply the same input limits and address removal used during training.

    Args:
        text: Plain homepage text, including navigation.

    Returns:
        Filtered text, or an empty string for short or blocked pages.
    """
    text = " ".join(text.split())[:40000]
    if _ERROR.search(text[:700]):
        return ""
    words = [w for w in text.lower().split() if not _LINK.search(w)]
    if len(words) < 50 or len(set(words)) < 25:
        return ""
    cleaned = " ".join(words)
    return cleaned if len(re.findall(WORD_PATTERN, cleaned)) >= 25 else ""


@cache
def _weights() -> dict:
    path = files("piedomains.classify").joinpath("government.json.gz")
    return json.loads(gzip.decompress(path.read_bytes()))


def _score(text: str, model: dict) -> GovernmentScore | None:
    # Only training installs scikit-learn. Its exporter checks this small sparse
    # TF-IDF dot product against decision_function on every usable page.
    tokens = re.findall(WORD_PATTERN, text)
    terms = Counter(tokens)
    terms.update(f"{a} {b}" for a, b in pairwise(tokens))
    features = model["features"]
    values = []
    products = []
    for term, count in terms.items():
        if term in features:
            idf, weight = features[term]
            value = (1 + math.log(count)) * idf
            values.append(value)
            products.append(weight * value)
    if not values:
        return None
    margin = model["intercept"] + math.fsum(products) / math.hypot(*values)
    threshold = model["threshold"]
    return {"margin": margin, "threshold": threshold, "flag": margin >= threshold}


def score_government(text: str) -> GovernmentScore | None:
    """Score resemblance to a US government homepage offline.

    Args:
        text: Plain homepage text with headings and navigation. Exclude the URL.

    Returns:
        A review flag, model margin and cutoff, or None for insufficient evidence.
        The margin is uncalibrated. A flag does not establish who owns the site.

    Raises:
        TypeError: If the input is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("Pass plain homepage text")
    cleaned = clean_text(text)
    return _score(cleaned, _weights()) if cleaned else None


def score_government_html(content: bytes) -> GovernmentScore | None:
    """Score saved HTML using the same page elements as the training captures.

    Args:
        content: Raw HTML response bytes. No URL is fetched.

    Returns:
        The text-based result or None if the document has no usable text.

    Raises:
        TypeError: If the input is not bytes.
    """
    if not isinstance(content, bytes):
        raise TypeError("Pass HTML bytes")
    try:
        page = html.fromstring(
            content[:1048576], parser=html.HTMLParser(no_network=True)
        )
    except etree.ParserError:
        return None
    for node in page.xpath(
        "//script|//style|//noscript|//svg|//template|//iframe|//form|//*[@hidden]"
    ):
        if node.getparent() is None:
            return None
        node.drop_tree()
    return score_government(" ".join(page.xpath("//text()")))
