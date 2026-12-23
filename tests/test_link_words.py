"""Words from the paths of a page's links join the text the model reads."""

from piedomains.extract.text import TextProcessor, link_words, page_head


def _page(*hrefs, title="T"):
    links = "".join(f'<a href="{h}">x</a>' for h in hrefs)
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
