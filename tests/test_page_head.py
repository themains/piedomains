"""The page's title and description lead the text the model reads.

On thumbnail pages trafilatura keeps only stray prose (a hidden login box, lorem
ipsum, a cookie notice) and drops the captions; the title still says what the site is.
"""

from piedomains.extract.text import TextProcessor, page_head

GRID = (
    "<!DOCTYPE html><html><head><title>Lush Stories - Free Sex Stories</title>"
    '<meta name="description" content="Erotic stories and adult chat"></head><body>'
    '<div style="display:none"><p>Lorem ipsum dolor sit amet, consectetur adipiscing '
    "elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.</p></div>"
    + "".join(f'<a href="/v/{i}"><img src="/t/{i}.jpg"></a>' for i in range(30))
    + "</body></html>"
)


def test_title_and_description_lead_the_model_text():
    text = TextProcessor.process_html_to_text(GRID)
    assert text.startswith(
        "lush stories - free sex stories erotic stories and adult chat"
    )


def test_description_falls_back_to_open_graph():
    html = (
        '<html><head><title>T</title><meta property="og:description" content="From OG">'
        "</head><body><p>x</p></body></html>"
    )
    assert page_head(html) == "T From OG"


def test_meta_name_is_matched_in_any_case():
    html = '<html><head><meta NAME="Description" content="Upper"></head><body></body></html>'
    assert page_head(html) == "Upper"


def test_whitespace_in_the_title_is_collapsed():
    assert page_head("<html><head><title>\n  A \n B </title></head></html>") == "A B"


def test_a_page_without_either_is_unchanged():
    html = "<html><body><p>Only body text here.</p></body></html>"
    assert page_head(html) == ""
    assert TextProcessor.process_html_to_text(
        html
    ) == TextProcessor.clean_and_normalize_text(TextProcessor.extract_text(html))


def test_unparseable_input_gives_no_head():
    assert page_head("") == ""
