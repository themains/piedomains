"""A model that fails says so on the row, and an LLM answers within its label set."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from piedomains import DomainClassifier
from piedomains.classify.image import ImageClassifier
from piedomains.classify.text import TextClassifier
from piedomains.config import configure
from piedomains.llm.config import LLMConfig
from piedomains.llm.response_parser import parse_llm_response
from piedomains.outcomes import build_report


@pytest.fixture
def pages(tmp_path):
    """Two fetched pages around one that could not be fetched."""

    def page(name):
        (tmp_path / f"{name}.html").write_text(
            "<p>" + f"{name} sells used furniture and lamps. " * 40 + "</p>"
        )
        Image.new("RGB", (8, 8)).save(tmp_path / f"{name}.png")
        return {
            "url": f"{name}.example",
            "domain": f"{name}.example",
            "fetch_success": True,
            "text_path": f"{name}.html",
            "image_path": f"{name}.png",
        }

    gone = {
        "url": "gone.example",
        "domain": "gone.example",
        "fetch_success": False,
        "error": "no such host",
        "error_code": "dns_error",
    }
    return {
        "domains": [page("first"), gone, page("second")],
        "config": {"cache_dir": str(tmp_path)},
    }


@pytest.mark.parametrize("method", ["text", "images", "combined"])
def test_a_model_that_cannot_load_is_named_on_each_fetched_page(
    pages, tmp_path, request, method
):
    """It raised, losing the fetched pages and the other rows' own reasons."""
    request.addfinalizer(lambda: configure(text_model="", image_model=""))
    missing = str(tmp_path / "no-such-model")
    configure(text_model=missing, image_model=missing)
    rows = DomainClassifier(str(tmp_path)).classify_from_collection(
        pages, method=method
    )
    assert [r["error_code"] for r in rows] == [
        "model_load_error",
        "dns_error",
        "model_load_error",
    ]
    assert [r["stage"] for r in rows] == ["infer", "fetch", "infer"]
    assert rows[0]["category"] is None and "Could not load" in rows[0]["error"]
    assert rows[0]["text_path"] == "first.html"
    assert set(rows[0]) == set(rows[1])
    report = build_report(rows, run_id="r")
    assert report["by_reason"] == {"model_load_error": 2, "dns_error": 1}


@pytest.mark.parametrize(
    ("method", "owner", "predict", "answer"),
    [
        (
            "text",
            TextClassifier,
            "_predict_text",
            {"text_label": "shopping", "text_prob": 0.9},
        ),
        ("images", ImageClassifier, "predict_proba", {"shopping": 0.9}),
    ],
)
def test_a_model_that_fails_on_one_page_is_that_rows_error(
    pages, tmp_path, method, owner, predict, answer
):
    """The message alone decided the code, so this one was reported as a timeout."""
    with (
        patch.object(owner, "load_models"),
        patch.object(owner, predict, side_effect=[RuntimeError("timeout"), answer]),
    ):
        rows = DomainClassifier(str(tmp_path)).classify_from_collection(
            pages, method=method
        )
    assert [r["error_code"] for r in rows] == ["model_error", "dns_error", None]
    assert rows[2]["category"] == "shopping"
    assert rows[0]["stage"] == "infer" and not rows[0]["retryable"]


@pytest.fixture
def llm(pages, tmp_path):
    """A configured classifier over one fetched page, and the fake provider."""
    from piedomains.llm import classifier as module

    one = {**pages, "domains": pages["domains"][:1]}
    with patch.object(module.litellm, "completion") as provider:
        facade = DomainClassifier(str(tmp_path))
        facade.configure_llm("openai", "fake", categories=["News", "Real Estate"])
        with patch.object(facade, "collect_content", return_value=one):
            yield facade, provider


def _reply(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _prompt(provider):
    content = provider.call_args.kwargs["messages"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


@pytest.mark.parametrize("mode", ["text", "image", "multimodal"])
def test_custom_instructions_reach_the_model(llm, mode):
    facade, provider = llm
    provider.return_value = _reply('{"category": "news"}')
    facade.classify_by_llm(
        ["first.example"], custom_instructions="Prefer {news}.", mode=mode
    )
    assert "Additional instructions: Prefer {news}.\n\nPlease" in _prompt(provider)
    facade.classify_by_llm(["first.example"], custom_instructions=" ", mode=mode)
    assert "Additional instructions" not in _prompt(provider)


def test_the_multimodal_shortcut_passes_them_too(llm):
    facade, provider = llm
    provider.return_value = _reply('{"category": "news"}')
    facade.classify_by_llm_multimodal(
        ["first.example"], custom_instructions="Be strict."
    )
    assert "Additional instructions: Be strict." in _prompt(provider)


@pytest.mark.parametrize("mode", ["text", "image", "multimodal"])
def test_a_label_outside_the_callers_list_is_an_error(llm, mode):
    facade, provider = llm
    provider.return_value = _reply('{"category": "blog", "confidence": 0.9}')
    (row,) = facade.classify_by_llm(["first.example"], mode=mode)
    assert row["category"] is None and row["categories"] == []
    assert row["error_code"] == "llm_error" and "'blog'" in row["error"]
    assert facade.get_llm_usage_stats()["errors"] == 1


def test_a_label_comes_back_as_the_caller_spelled_it(llm):
    facade, provider = llm
    provider.return_value = _reply('{"category": " real estate ", "confidence": 0.9}')
    (row,) = facade.classify_by_llm(["first.example"])
    assert (row["category"], row["error"]) == ("Real Estate", None)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("news", "news"),
        ("**Real Estate**.", "real estate"),
        ("Category: real estate\nConfidence: 0.7", "real estate"),
        ("The category is child-safe.", "child-safe"),
        ("1. **Category:** News - local paper", "news"),
        ("Not classified as real.\nCategory: news", "news"),
        ("Category: news\r\nConfidence: 0.8", "news"),
    ],
)
def test_an_answer_in_prose_is_read(reply, expected):
    allowed = ["real", "news", "child", "child-safe", "real estate"]
    assert parse_llm_response(reply, allowed)["category"] == expected


@pytest.mark.parametrize(
    "reply",
    [
        "This is not a news site.",
        "Category: newsletter",
        "Category: blog",
        "Category: blog. It should not be classified as News.",
        "Category: News Media",
        "Category: News or Sports",
        "Category: News\nCategory: Sports",
        "Category: News\r\nCategory: Sports",
        "I would not use category: News",
        "I could not open the page.",
    ],
)
def test_mentioning_a_label_is_not_an_answer(reply):
    with pytest.raises(ValueError, match="no configured category"):
        parse_llm_response(reply, ["news", "sports"])


@pytest.mark.parametrize("bad", ["news", ["news", " "], ["news", None]])
def test_categories_must_be_a_list_of_names(bad):
    with pytest.raises(ValueError, match="list of non-empty strings"):
        LLMConfig(provider="openai", model="fake", categories=bad)


@pytest.mark.parametrize("mode", ["text", "image", "multimodal"])
def test_an_llm_run_answers_every_input_in_order(pages, tmp_path, mode):
    """Pages that were not fetched, or lacked what the mode needs, had no row."""
    from piedomains.llm import classifier as module

    first, gone, second = pages["domains"]
    thin = {
        **second,
        "url": "thin.example",
        "domain": "thin.example",
        "text_path": None,
        "error": "only 11 words",
        "error_code": "thin_content",
    }
    blind = {**second, "url": "blind.example", "domain": "blind.example"}
    blind["image_path"] = None
    entries = [gone, first, thin, blind, {**second, "url": "https://second.example/a"}]
    with patch.object(module.litellm, "completion") as provider:
        facade = DomainClassifier(str(tmp_path))
        facade.configure_llm("openai", "fake", categories=["shopping"])
        provider.reset_mock()
        provider.return_value = _reply('{"category": "shopping", "confidence": 0.9}')
        with patch.object(
            facade, "collect_content", return_value={**pages, "domains": entries}
        ):
            rows = facade.classify_by_llm([e["url"] for e in entries], mode=mode)
    assert [r["url"] for r in rows] == [e["url"] for e in entries]
    assert [r["error_code"] for r in rows] == [
        "dns_error",
        None,
        "thin_content" if mode == "text" else None,
        "missing_screenshot" if mode == "image" else None,
        None,
    ]
    assert [r["status"] for r in rows] == [
        "failed" if r["error_code"] else "ok" for r in rows
    ]
    assert len({frozenset(r) for r in rows}) == 1
    assert provider.call_count == sum(r["status"] == "ok" for r in rows)


def test_a_bad_mode_is_refused_before_anything_is_fetched(llm):
    facade, provider = llm
    with pytest.raises(ValueError, match="mode must be one of"):
        facade.classify_by_llm(["first.example"], mode="images")
    facade.collect_content.assert_not_called()


def test_a_null_category_is_not_the_label_none():
    with pytest.raises(ValueError, match="missing 'category'"):
        parse_llm_response('{"category": null}', ["None", "news"])


def test_a_lost_html_file_leaves_the_screenshot_to_ask_about(llm, pages, tmp_path):
    facade, provider = llm
    provider.return_value = _reply('{"category": "news"}')
    (tmp_path / pages["domains"][0]["text_path"]).unlink()
    (row,) = facade.classify_by_llm_multimodal(["first.example"])
    assert (row["category"], row["error"]) == ("News", None)
    (row,) = facade.classify_by_llm(["first.example"])
    assert row["error_code"] == "missing_input_path"
