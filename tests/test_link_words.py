"""Words from the paths of a page's links join the text the model reads."""

from piedomains.extract.text import TextProcessor, link_words, page_head


def _page(*hrefs, title="T", anchor="x"):
    links = "".join(f'<a href="{h}">{anchor}</a>' for h in hrefs)
    return f"<html><head><title>{title}</title></head><body>{links}</body></html>"


def test_path_words_most_frequent_first():
    html = _page("/casino/slots/bonus", "/casino/poker", "/casino/slots/2024.html")
    assert link_words(html) == "casino slots bonus poker"


def test_digits_suffixes_and_single_letters_are_dropped():
    assert link_words(_page("/p/123/news-today.php", "/a/b/c.aspx")) == "news today"


def test_only_the_path_counts_not_the_linked_site():
    assert link_words(_page("https://pornhub.com/cooking/recipes")) == "cooking recipes"


def test_links_that_are_not_pages_are_skipped():
    html = _page("mailto:sales@x.com", "tel:+15551234", "javascript:void(0)", "#top")
    assert link_words(html) == ""


def test_a_malformed_href_is_skipped_not_raised():
    assert link_words(_page("http://[broken", "/garden/tools")) == "garden tools"


def test_k_caps_the_words():
    html = _page(*(f"/w{i:c}{i:c}" for i in range(ord("a"), ord("z") + 1)))
    assert len(link_words(html, k=5).split()) == 5


def test_nothing_to_read_gives_empty():
    assert link_words("") == ""
    assert link_words("<html><head></head><body></body></html>") == ""


def test_link_words_follow_the_title_in_the_model_text():
    html = _page("/bankowosc/konta", title="Logowanie")
    text = TextProcessor.process_html_to_text(html)
    assert text.startswith("logowanie bankowosc konta")


def test_page_head_leaves_them_out():
    # The fetcher's thin-page floor reads page_head: a page of links and no text
    # must still count as thin there.
    assert page_head(_page("/casino/slots", title="Parked")) == "Parked"


# A page of links and no prose, like a parking page's link farm: link words alone
# must not carry it over any thin-page floor.
_FARM_WORDS = [
    "loan",
    "car",
    "poker",
    "hotel",
    "casino",
    "flights",
    "insurance",
    "mortgage",
    "credit",
    "lawyer",
    "dentist",
    "rehab",
    "diet",
    "pills",
    "crypto",
    "bitcoin",
    "forex",
    "trading",
    "betting",
    "slots",
    "bonus",
    "jackpot",
    "dating",
    "singles",
    "cruise",
    "rental",
    "lease",
    "solar",
    "roofing",
    "plumbing",
    "moving",
    "storage",
    "tutoring",
    "degree",
    "nursing",
    "pharmacy",
    "vitamins",
    "skincare",
    "jewelry",
    "watches",
    "perfume",
]
# Enough distinct link words (40) to clear the 30-token floor if they were counted.
FARM = _page(*(f"/best-{w}" for w in _FARM_WORDS), anchor='<img src="/t.png">')
PROSE = (
    "<html><head><title>Daily Gazette</title></head><body><article><p>"
    + "The city council met on Tuesday to debate the budget for schools roads parks "
    "libraries water police and the new transit line, voting late into the night. "
    * 3
    + "</p></article></body></html>"
)


def test_page_texts_keeps_link_words_out_of_what_is_counted():
    texts = TextProcessor.page_texts(FARM)
    assert "poker" in texts.model.split()
    assert "poker" not in texts.countable.split()


def test_a_link_farm_is_thin_for_the_classifier(tmp_path):
    from piedomains.classify.text import TextClassifier
    from piedomains.collection import cache_stem
    from piedomains.outcomes import ErrorCode

    (tmp_path / "html").mkdir()
    (tmp_path / "html" / f"{cache_stem('farm.com', None)}.html").write_text(FARM)
    classifier = TextClassifier.__new__(TextClassifier)
    classifier.cache_dir = tmp_path
    classifier.archive_date = None
    row = classifier._classify_single_domain("farm.com")
    assert row["error_code"] == ErrorCode.EMPTY_TEXT.value or (
        row["error_code"] == ErrorCode.THIN_CONTENT.value
    )


def test_a_link_farm_capture_is_thin():
    from piedomains.fetch.base import FetchResult, read_capture
    from piedomains.outcomes import ErrorCode

    result = FetchResult(url="https://farm.com/", success=False)
    assert not read_capture(result, FARM, "Common Crawl capture")
    assert result.error_code == ErrorCode.THIN_CONTENT.value


def test_a_link_farm_is_not_training_data(tmp_path):
    from piedomains.training import prepare_text

    for domain, html in (("farm.com", FARM), ("gazette.com", PROSE)):
        (tmp_path / "corpus" / "news").mkdir(parents=True, exist_ok=True)
        (tmp_path / "corpus" / "news" / f"{domain}.html").write_text(html)
    out = tmp_path / "out"
    prepare_text.main(
        ["--corpus", str(tmp_path / "corpus"), "--out", str(out), "--min-docs", "0"]
    )
    written = "".join(p.read_text() for p in out.glob("*.jsonl"))
    assert "gazette.com" in written
    assert "farm.com" not in written
