"""Experimental government homepage scoring, independent of topic prediction."""

import codecs
import gzip
import json
import lzma
import math
import re
import unicodedata
from collections import Counter
from functools import cache
from importlib.resources import files
from itertools import pairwise
from typing import Literal, TypedDict

import lxml.etree as etree
from lxml import html

Profile = Literal["us", "international"]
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


def clean_text(text: str, *, model: Profile = "us") -> str:
    """Apply the same input limits and address removal used during training.

    Args:
        text: Plain homepage text, including navigation.
        model: Choose the US or international text filters.

    Returns:
        Filtered text, or an empty string for short or blocked pages.
    """
    text = " ".join(text.split())[:40000]
    if _ERROR.search(text[:700]):
        return ""
    # Preserve surrounding Japanese prose even without word boundaries.
    if model == "international" and re.search("[ぁ-ヿ一-鿿]", text):
        text = re.sub(r"(?:https?://|www\.)[!-~]+", " ", text, flags=re.I)
    words = [w for w in text.lower().split() if not _LINK.search(w)]
    if model == "international":
        # Languages such as Japanese need no spaces between words.
        normalized = unicodedata.normalize("NFC", " ".join(words))
        letters = " ".join(re.findall(r"[^\W\d_]+", normalized))
        if (
            len(letters.replace(" ", "")) < 150
            or len({letters[i : i + 3] for i in range(len(letters) - 2)}) < 70
        ):
            return ""
        return letters
    if len(words) < 50 or len(set(words)) < 25:
        return ""
    cleaned = " ".join(words)
    return cleaned if len(re.findall(WORD_PATTERN, cleaned)) >= 25 else ""


@cache
def _weights(model: Profile) -> dict:
    filename = (
        "government-intl.json.xz" if model == "international" else "government.json.gz"
    )
    path = files("piedomains.classify").joinpath(filename)
    decompress = lzma.decompress if model == "international" else gzip.decompress
    return json.loads(decompress(path.read_bytes()))


def _score(text: str, model: dict) -> GovernmentScore | None:
    # Only training installs scikit-learn. Its exporter checks this small sparse
    # TF-IDF dot product against decision_function on every usable page.
    features = model["features"]
    if model.get("analyzer") == "char":
        terms = Counter(
            text[i : i + n]
            for n in (3, 4)
            for i in range(len(text) - n + 1)
            if text[i : i + n] in features
        )
    else:
        tokens = re.findall(WORD_PATTERN, text)
        terms = Counter(tokens)
        terms.update(f"{a} {b}" for a, b in pairwise(tokens))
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


def score_government(text: str, *, model: Profile = "us") -> GovernmentScore | None:
    """Score resemblance to a government homepage offline.

    Args:
        text: Plain homepage text with headings and navigation. Exclude the URL.
        model: Use "us" for US sites or "international" for multilingual scoring.

    Returns:
        A review flag, model margin and cutoff, or None for insufficient evidence.
        The margin is uncalibrated. A flag does not establish who owns the site.

    Raises:
        TypeError: If the input is not a string.
        ValueError: If the model name is unknown.
    """
    if not isinstance(text, str):
        raise TypeError("Pass plain homepage text")
    if model not in ("us", "international"):
        raise ValueError("Choose 'us' or 'international'")
    cleaned = clean_text(text, model=model)
    return _score(cleaned, _weights(model)) if cleaned else None


def score_government_html(
    content: bytes, *, model: Profile = "us"
) -> GovernmentScore | None:
    """Score saved HTML using the same page elements as the training captures.

    Args:
        content: Raw HTML response bytes. No URL is fetched.
        model: Use "us" for US sites or "international" for multilingual scoring.

    Returns:
        The text-based result or None if the document has no usable text.

    Raises:
        TypeError: If the input is not bytes.
        ValueError: If the model name is unknown.
    """
    if not isinstance(content, bytes):
        raise TypeError("Pass HTML bytes")
    if model not in ("us", "international"):
        raise ValueError("Choose 'us' or 'international'")
    body = content[:1048576]
    encoding = None
    if model == "international":
        try:
            # A byte limit can cut off the last code point of valid UTF-8.
            decoder = codecs.getincrementaldecoder("utf-8")()
            decoder.decode(body, final=len(body) == len(content))
            if trailing := decoder.getstate()[0]:
                body = body[: -len(trailing)]
            encoding = "utf-8"
        except UnicodeDecodeError:
            encoding = None
    try:
        page = html.fromstring(
            body, parser=html.HTMLParser(no_network=True, encoding=encoding)
        )
    except etree.ParserError:
        return None
    for node in page.xpath(
        "//script|//style|//noscript|//svg|//template|//iframe|//form|//*[@hidden]"
    ):
        if node.getparent() is None:
            return None
        node.drop_tree()
    return score_government(" ".join(page.xpath("//text()")), model=model)
