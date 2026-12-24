#!/usr/bin/env python3
"""Text processing utilities for domain content analysis.

Handles HTML content extraction, text cleaning, and preprocessing.
"""

import re
import string
from collections import Counter
from typing import NamedTuple

from bs4 import BeautifulSoup
from bs4.element import Comment

from ..classify.constants import most_common_words
from ..logs import get_logger

logger = get_logger()

#: Matches the fetcher's overlay mark (:data:`piedomains.fetch.consent.OVERLAY_ATTR`)
#: in any case. Spelled out rather than imported: extraction must not load the fetcher.
_OVERLAY_ATTR = "data-piedomains-overlay"
_ANY_MARK_RE = re.compile(re.escape(_OVERLAY_ATTR), re.IGNORECASE)


def neutralize_marks(html_content: str) -> str:
    """Rename overlay marks the fetcher did not write, so nothing drops them.

    A plain case-insensitive replace, not a tag-aware one: a pattern for "inside a
    start tag" misses marks lxml still parses (a quoted ``>`` earlier in the tag, an
    upper-case name), and a missed mark would let a site hide its own content. A
    mention in prose is renamed too, which costs nothing.

    Args:
        html_content: HTML from a source that never marks (an archive capture).

    Returns:
        str: The HTML with every occurrence renamed to ``data-site-overlay``.
    """
    return _ANY_MARK_RE.sub("data-site-overlay", html_content)


def drop_overlays(html_content: str) -> str:
    """Remove elements the fetcher marked as notices drawn over the page.

    **Why.** Six Hearst papers (ctpost.com, timesunion.com, ...) reduced to the same
    52-word privacy notice: the homepage is headline lists, trafilatura looks for
    prose, and the only prose on the page is the notice pinned to the bottom of the
    window. The model then labeled one identical text six different ways from the
    domain name alone (``webmail`` at 0.93).

    HTML without the mark is returned untouched, so the training corpus and
    archive.org captures extract exactly as before.

    Args:
        html_content: Raw HTML, possibly carrying overlay marks.

    Returns:
        str: The HTML with marked elements removed.
    """
    if not _ANY_MARK_RE.search(html_content):
        return html_content
    from lxml import html as lxml_html

    try:
        tree = lxml_html.document_fromstring(html_content)
    except Exception as e:  # lxml's ParserError, ValueError; never lose the page
        logger.warning(f"could not parse HTML to drop overlays: {e}")
        return html_content
    # The parser decides what is marked, so this check and the drop cannot disagree.
    # No marks (the name only in prose) means the original HTML, not a reserialization.
    # Only inside <body>: the fetcher never marks <html>, <head> or <body>, and the
    # root has no parent to be dropped from.
    marked = tree.xpath(f"//body//*[@{_OVERLAY_ATTR}]")
    if not marked:
        return html_content
    for element in marked:
        element.drop_tree()
    # Serialize the tree, not the root, so the doctype survives: the legacy extractor
    # reads a missing one as the word "html".
    return str(lxml_html.tostring(tree.getroottree(), encoding="unicode"))


def page_head(html_content: str) -> str:
    """The page's ``<title>`` and meta description, as one line of text.

    Both are read from the document's ``<head>`` only. The description is
    ``<meta name="description">``, or ``og:description`` when that is missing, the
    same fallback the fetcher uses for ``meta_description``.

    Args:
        html_content: Raw HTML.

    Returns:
        str: Title and description joined by a space; ``""`` when the page has
        neither or cannot be parsed.
    """
    from lxml import html as lxml_html

    try:
        tree = lxml_html.document_fromstring(html_content)
    except Exception:  # lxml's ParserError, ValueError on empty input
        return ""
    # Only the document's head: a <title> in the body belongs to an SVG graphic,
    # often a button in a cookie notice.
    head = tree.find("head")
    if head is None:
        return ""
    title = head.findtext("title") or ""
    named, open_graph = "", ""
    for meta in head.iter("meta"):
        content = meta.get("content") or ""
        if not named and (meta.get("name") or "").lower() == "description":
            named = content
        elif not open_graph and meta.get("property") == "og:description":
            open_graph = content
    description = named or open_graph
    return " ".join(
        " ".join(part.split()) for part in (title, description) if part.strip()
    )


class PageTexts(NamedTuple):
    """What the model reads, and what a thin-page floor counts."""

    model: str
    countable: str


_DIGITS = re.compile(r"[0-9]+")
_PAGE_SUFFIX = re.compile(r"\.(html?|php|aspx?|jsp)$")
_PATH_SEPARATORS = re.compile(r"[/\-_=?:.+%\s]+")
#: What the URL standard strips from anywhere in a URL before parsing it.
_URL_NOISE = re.compile(r"[\t\n\r]")


def link_words(html_content: str, k: int = 50) -> str:
    """The ``k`` most frequent words in the paths of the page's links.

    ``/casino/slots/bonus`` gives ``casino slots bonus``: a site's navigation names
    its sections even when the title and the visible text do not (a bank's login page
    titled "Logowanie" links to ``/bankowosc-elektroniczna``). The idea and the recipe
    (top 50 words from hrefs) follow Homepage2Vec (Lugeon et al., 2022). Only the path
    is read, so the names of other sites a page links to are not counted. Digits and
    page suffixes such as ``.html`` are dropped, and one-letter fragments are skipped.

    Measured before shipping, on cached live HTML with the current model (trained
    without them): on 1,024 held-out UT1 x Tranco domains never used to choose the
    change, correct labels went from 682 to 697 (+25 fixed, -10 broken, McNemar
    p=0.017), ``adult`` recall from 149 to 152 of 200, with one new false positive.
    Corrections came after that measurement, none chosen by score: splitting on
    whitespace too (so ``2024.html`` leaves no blank "word"); keeping link words out
    of every thin-page floor (:meth:`TextProcessor.page_texts`), which refuses three
    pages link words alone had carried over it; and reading only http(s) and relative
    links outside dismissed notices, in any letter case. As shipped: 696 correct, +25
    fixed, -11 broken, p=0.029, ``adult`` recall 151 of 200.

    Args:
        html_content: Raw HTML.
        k: How many words to keep.

    Returns:
        str: The words, most frequent first, joined by spaces; ``""`` when the page
        has no links or cannot be parsed.
    """
    from urllib.parse import urlsplit

    from lxml import html as lxml_html

    try:
        tree = lxml_html.document_fromstring(html_content)
    except Exception:  # lxml's ParserError, ValueError on empty input
        return ""
    # A notice the fetcher dismissed is left out of the text, so its links are too.
    for element in tree.xpath(f"//body//*[@{_OVERLAY_ATTR}]"):
        element.drop_tree()
    counts: Counter[str] = Counter()
    for anchor in tree.iter("a"):
        # As a browser reads it: tabs and newlines removed, control characters and
        # spaces trimmed from both ends, a backslash as a slash.
        href = _URL_NOISE.sub("", anchor.get("href") or "")
        href = href.strip("".join(map(chr, range(0x21)))).replace("\\", "/")
        try:
            parts = urlsplit(href)
        except ValueError:  # a malformed href, such as "http://[x"
            continue
        # Pages only: relative references and http(s). mailto:, tel:, javascript:
        # and data: name no section of the site, in any letter case.
        if parts.scheme.lower() not in ("", "http", "https"):
            continue
        # A browser takes "///other.example/x", "https:////other.example/x" and
        # "http:other.example/x" to other.example; urlsplit leaves the host in the
        # path. Skipped, so no other site's name is read as a section of this one.
        if not parts.netloc and (parts.scheme or href.startswith("//")):
            continue
        path = _PAGE_SUFFIX.sub(" ", _DIGITS.sub(" ", parts.path.lower()))
        counts.update(w for w in _PATH_SEPARATORS.split(path) if len(w) > 1)
    return " ".join(word for word, _ in counts.most_common(k))


#: Characters that, alone, make a token carry no meaning. Kept as a frozenset because
#: this runs per token over the whole corpus.
_PUNCTUATION = frozenset(string.punctuation + "|\u2013\u2014\u2022\u00b7\u2026")

# Global variables for NLTK data - will be initialized when needed
words = None
stop_words = None


def _initialize_nltk():
    """Initialize NLTK data with proper error handling."""
    global words, stop_words

    if words is not None and stop_words is not None:
        return  # Already initialized

    try:
        import nltk  # pyright: ignore[reportMissingImports]

        # Download required NLTK data
        nltk.download("stopwords", quiet=True)
        nltk.download("words", quiet=True)
        nltk.download("wordnet", quiet=True)
        nltk.download("punkt", quiet=True)

        # Import and initialize corpora
        from nltk.corpus import (  # pyright: ignore[reportMissingImports]
            stopwords,
        )

        words = set(nltk.corpus.words.words())
        stop_words = set(stopwords.words("english"))

    except Exception as e:
        logger.warning(f"NLTK initialization failed: {e}")
        # Fallback to basic word sets if NLTK fails
        words = set()
        stop_words = set()


class TextProcessor:
    """Handles text extraction and cleaning from HTML content."""

    @staticmethod
    def extract_text_from_html(html_content: str) -> str:
        """Extract clean, visible text from HTML content.

        Args:
            html_content: Raw HTML content

        Returns:
            str: Cleaned visible text content
        """
        try:
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text and filter out comments
            texts = soup.find_all(string=True)
            visible_texts = []

            for element in texts:
                parent = element.parent
                if (
                    parent is not None
                    and parent.name
                    not in [
                        "style",
                        "script",
                        "meta",
                        "title",
                    ]
                    and not isinstance(element, Comment)
                ):
                    text = element.strip()
                    if text:
                        visible_texts.append(text)

            return " ".join(visible_texts)

        except Exception as e:
            logger.error(f"Error extracting text from HTML: {e}")
            return ""

    @staticmethod
    def clean_and_normalize_text(text: str) -> str:
        """Normalize page text for the model.

        **What this used to do, and why it was wrong.** Until v0.12.0 this deduplicated
        tokens twice, sorted them alphabetically, and dropped every non-ASCII character.
        The model therefore received an alphabetised *set* of words -- the stored training
        text is literally ``"accueil adresse alfonso aller anciens animation ans
        archives..."``. Across 14 real cached pages that discarded **73% of all words**,
        and `asahi.com` kept 2.7% of its own.

        Three things were lost, and each matters more than it sounds:

        * **Term frequency.** 200 mentions of "sports" and one sportsbook advert in the
          footer weighed exactly the same. That is the mechanism behind `deadspin.com`
          being classified `gamble` at 0.98 confidence, and 13% of predictions on
          Tranco-top-100k domains landing in blockable categories.
        * **Word order**, to an alphabetical sort -- which nullifies the entire reason to
          use a contextual encoder.
        * **Every non-Latin script**, which made a *multilingual* model multilingual in
          name only.

        None of it was unreasonable for the model this pipeline was built for: a
        ``GlobalAveragePooling1D`` bag-of-embeddings is order-invariant by construction.
        The preprocessing simply was not revisited when the model became mmBERT.

        So this now extracts, collapses whitespace and lowercases. Nothing else. A
        transformer wants sentences.

        Set ``text_cleaning="legacy"`` in the config to restore the old behavior, which
        is required to reproduce v0.11.0 and earlier.

        Args:
            text: Raw text to clean

        Returns:
            str: Normalized text, order and frequency intact.

        Raises:
            AttributeError: If the input is not of the expected type.
        """
        if not isinstance(text, str):
            raise AttributeError("Input must be a string")

        from ..config import get_config

        if get_config().text_cleaning == "legacy":
            return TextProcessor._clean_legacy(text)

        # Collapse runs of whitespace so the tokenizer is not fed page layout, and
        # lowercase because the model is uncased.
        #
        # Standalone punctuation is *kept* by default, which is not what I expected.
        # Table pipes and layout dashes are 4.8% of tokens and 40% of the p99 page, so
        # dropping them looked obviously right. Trained both ways on otherwise identical
        # corpora, dropping them measured worse: Curlie agreement 0.543 -> 0.523,
        # held-out macro-F1 0.7267 -> 0.7134, and deadspin.com went back to `gamble`.
        # Structural punctuation evidently says something about what kind of page this is.
        #
        # `strip_punctuation=True` restores the other behavior. Do not flip the default
        # without retraining: the model is fitted to whichever form it was shown.
        collapsed = re.sub(r"\s+", " ", text).strip().lower()
        if not get_config().strip_punctuation:
            return collapsed
        return " ".join(
            word
            for word in collapsed.split()
            if not all(c in _PUNCTUATION for c in word)
        )

    @staticmethod
    def _clean_legacy(text: str) -> str:
        """The pre-0.12.0 cleaner, kept so earlier numbers stay reproducible.

        Deduplicates, sorts alphabetically and strips non-ASCII. See
        :meth:`clean_and_normalize_text` for why none of that survives by default.

        Args:
            text: Raw text to clean

        Returns:
            str: Cleaned, deduplicated, alphabetically sorted tokens.
        """
        _initialize_nltk()

        text = re.sub(r"\d+", "", text)
        tokens = list(set(text.split()))

        table = str.maketrans("", "", string.punctuation)
        tokens = [w.translate(table) for w in tokens]
        tokens = [w.lower() for w in tokens if w.isalpha()]
        tokens = [w for w in tokens if w.isascii()]

        from ..config import get_config

        if words and get_config().filter_non_english:
            tokens = [w for w in tokens if w in words]
        if stop_words:
            tokens = [w for w in tokens if w not in stop_words]
        tokens = [word for word in tokens if len(word) > 1]
        tokens = [w for w in tokens if w not in most_common_words]

        return " ".join(sorted(set(tokens)))

    @classmethod
    def process_html_to_text(cls, html_content: str) -> str:
        """Complete pipeline: the page's title and description, then its text, cleaned.

        **Why the title and description lead.** trafilatura is built for articles. On a
        page of thumbnails, such as a video site, the content is link captions, which
        it discards as boilerplate, and what survives is whatever prose is left: a
        hidden login box, placeholder lorem ipsum, a cookie notice. The title still
        says what the site is. On the 1,558 rows of the UT1 evaluation set, scored on the
        same cached live HTML both ways (a row with no page counts as wrong), correct
        labels went from 878 to 942, and `adult` recall from 135 to 143 of 188 with
        false positives from 7 to 5. The model was
        trained without them; training builds its text with this function, so a
        retrain includes them.

        Args:
            html_content: Raw HTML content

        Returns:
            str: Clean, processed text ready for model input
        """
        return cls.page_texts(html_content).model

    @classmethod
    def page_texts(cls, html_content: str) -> PageTexts:
        """The model text, and the text every thin-page floor counts.

        They differ by the link words: the model reads them (measured, see
        :func:`link_words`), but a floor that counted them would let a page of links
        and no prose, such as a parking page's link farm, pass as content.

        Args:
            html_content: Raw HTML content.

        Returns:
            PageTexts: ``model`` and ``countable``, both cleaned.
        """
        raw_text = cls.extract_text(html_content)
        head = page_head(html_content)
        links = link_words(html_content)
        countable = cls.clean_and_normalize_text(
            f"{head}\n{raw_text}" if head else raw_text
        )
        lead = " ".join(part for part in (head, links) if part)
        model = cls.clean_and_normalize_text(
            f"{lead}\n{raw_text}" if lead else raw_text
        )
        return PageTexts(model=model, countable=countable)

    @staticmethod
    def extract_with_trafilatura(html_content: str) -> str:
        """Extract main content using trafilatura.

        trafilatura powers FineWeb and RefinedWeb and tops the WCXB benchmark on
        articles, and it is the default here — see ``config.py`` for the
        measurement. An earlier note in this file said the opposite, that it was
        worse at 16 of 33 pages under the token floor against the legacy
        cleaner's 14. That comparison was invalid: it counted trafilatura's raw
        words against the legacy path's *cleaned* tokens, and the legacy cleaner
        deduplicated, so the two sides were not the same quantity.

        What it does discard is navigation and tile chrome. That costs
        site-level signal on a homepage and removes a great deal of noise: on
        ``deadspin.com`` it cuts gambling tokens from 260 (7.1% of the page) to
        7 (1.1%), which only started to matter once the cleaner stopped
        collapsing repeated words to one.

        Args:
            html_content: Raw HTML content.

        Returns:
            str: Extracted main content, or ``""`` when nothing was found.
        """
        # trafilatura ships py.typed but pyright does not resolve it from this
        # lazily-imported position; the runtime import is exercised by tests.
        import trafilatura  # pyright: ignore[reportMissingImports]

        try:
            return (
                trafilatura.extract(
                    html_content,
                    include_comments=False,
                    include_tables=True,
                    favor_recall=True,
                )
                or ""
            )
        except Exception as e:  # never let an extractor failure kill a fetch
            logger.warning(f"trafilatura extraction failed: {e}")
            return ""

    @classmethod
    def extract_text(cls, html_content: str) -> str:
        """Extract page text using the configured extractor.

        Defaults to trafilatura (see ``config.py``); ``extractor = "legacy"`` selects
        the visible-text walk. Elements the fetcher marked as notices drawn over the
        page are removed first, whichever extractor runs.

        Args:
            html_content: Raw HTML content.

        Returns:
            str: Extracted text, falling back to the legacy walk if the
            configured extractor returns nothing.
        """
        from ..config import get_config

        html_content = drop_overlays(html_content)
        which = get_config().extractor
        if which == "trafilatura":
            text = cls.extract_with_trafilatura(html_content)
            # Fall back rather than lose the page: trafilatura is precision-first
            # and returns nothing on some layouts the legacy walk still handles.
            return text or cls.extract_text_from_html(html_content)
        return cls.extract_text_from_html(html_content)
