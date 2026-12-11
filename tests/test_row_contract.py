"""Every classify path returns rows with the same documented shape and consistent outcomes.

Each test elsewhere checks a few fields on one path, which is how a row with a
prediction came to say "failed", rows lost keys the docs promise, and a cache hit
relabeled archived content as live. These tests run the public entry points over one
small fake web -- every route a row can take -- and assert the same invariants on all
of them. Only the network and the models are faked.
"""

import asyncio
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from piedomains import DomainClassifier, classify_domains
from piedomains.fetchers import FetchResult
from piedomains.fusion import FusionWeights
from piedomains.labels import project

# Every row carries these keys, whatever produced it.
ROW_KEYS = {
    "url",
    "domain",
    "text_path",
    "image_path",
    "date_time_collected",
    "source",
    "snapshot_timestamp",
    "model_used",
    "category",
    "confidence",
    "categories",
    "reason",
    "error",
    "raw_predictions",
    "status",
    "stage",
    "error_code",
    "retryable",
}

CHECKPOINT_LABELS = ["adult", "news", "shopping"]
LABELS, _ = project(CHECKPOINT_LABELS)


def _words(marker: str) -> str:
    return " ".join([marker] * 60)


# url -> what the fake web serves for it
PAGES = {
    "news.example": {"text": _words("news")},
    "shop.example": {"text": _words("shopping")},
    "thin.example": {"text": "hello there"},  # screenshot, too little text
    "dead.example": {"fail": "dns_error"},
    "old.example": {
        "text": _words("news"),
        "source": "archive",
        "ts": "20100101041727",
    },
    "boom.example": {"text": _words("boom")},  # the text model raises
    "noshot.example": {"text": _words("shopping"), "shot": False},  # screenshot failed
    # Two pages of one site, with different content.
    "site.example/news": {"text": _words("news")},
    "site.example/shop?page=2": {"text": _words("shopping")},
    # A trailing slash names a different page.
    "site.example/catalog": {"text": _words("news")},
    "site.example/catalog/": {"text": _words("shopping")},
    # Client-side routes: one HTML document, different pages.
    "spa.example/#/news": {"text": _words("news")},
    "spa.example/#/shop": {"text": _words("shopping")},
    # The same host over http and https can serve different sites.
    "plain.example": {"text": _words("news")},
    "http://plain.example": {"text": _words("shopping")},
    # Two screenshot-only pages of one site that look different.
    "gallery.example/a": {"text": "hello there", "looks": "news"},
    "gallery.example/b": {"text": "hello there", "looks": "shopping"},
}


def _fetch(url: str, image_file: Path) -> FetchResult:
    name = url.split("://", 1)[-1]
    if name.endswith("/") and name.count("/") == 1:
        name = name[:-1]
    spec = PAGES.get(url.rstrip("/")) if url.startswith("http://") else None
    spec = spec or PAGES[name]
    if "fail" in spec:
        return FetchResult(
            url=url, success=False, error="name not resolved", error_code=spec["fail"]
        )
    shot = spec.get("shot", True)
    if shot:
        image_file.parent.mkdir(parents=True, exist_ok=True)
        image_file.write_bytes(spec.get("looks", "png").encode())
    return FetchResult(
        url=url,
        success=True,
        # Like the real fetcher, a thin page keeps its screenshot and drops its HTML.
        html=(
            f"<html><body><p>{spec['text']}</p></body></html>"
            if len(spec["text"].split()) > 30
            else ""
        ),
        screenshot_path=str(image_file) if shot else "",
        source=spec.get("source", "live"),
        snapshot_timestamp=spec.get("ts", ""),
        error="" if len(spec["text"].split()) > 30 else "thin",
        error_code="" if len(spec["text"].split()) > 30 else "thin_content",
    )


class FakeFetcher:
    max_parallel = 1

    def __init__(self):
        self.calls = 0

    def fetch_both(self, url, image_path):
        self.calls += 1
        return _fetch(url, Path(image_path))

    async def fetch_batch(self, urls, screenshot_paths):
        self.calls += len(urls)
        return [
            _fetch(u if "://" in u else f"https://{u}", Path(p))
            for u, p in zip(urls, screenshot_paths, strict=True)
        ]


class _Encoded(dict):
    def to(self, _device):
        return self


def _text_model_load(self, latest=False):
    import torch

    def tokenizer(text, **_):
        if "boom" in text:
            raise RuntimeError("model forward failed")
        return _Encoded(text=text)

    def model(text):
        scores = [5.0 if label in text else 0.0 for label in CHECKPOINT_LABELS]

        class Out:
            logits = torch.tensor([scores])

        return Out

    self._tokenizer, self._model = tokenizer, model
    self._labels, self._temperature = CHECKPOINT_LABELS, 1.0
    self._max_length, self._device = 512, "cpu"


def _image_scores(self, image_path):
    if "boom" in str(image_path):
        raise RuntimeError("image model forward failed")
    path = Path(image_path)
    looks = (
        (path if path.is_absolute() else self.cache_dir / path).read_bytes().decode()
    )
    if looks in LABELS:
        return {looks: 0.9, "adult": 0.1}
    return {"news": 0.6, "adult": 0.4}  # the screenshot model covers a subset


@pytest.fixture
def web(tmp_path):
    fetcher = FakeFetcher()
    with (
        patch("piedomains.data_collector.get_fetcher", return_value=fetcher),
        patch("piedomains.text.TextClassifier.load_models", _text_model_load),
        patch(
            "piedomains.image.ImageClassifier.load_models",
            lambda self, latest=False: None,
        ),
        patch("piedomains.image.ImageClassifier.predict_proba", _image_scores),
        patch("piedomains.image.ImageClassifier._backbone_name", lambda self: "fake"),
        patch(
            "piedomains.fusion.load_fusion_weights",
            return_value=FusionWeights(text=(0.5,), labels=tuple(LABELS)),
        ),
    ):
        yield DomainClassifier(cache_dir=str(tmp_path)), fetcher


def _check(run: dict, requested: list[str]) -> list[dict]:
    rows, report = run["results"], run["report"]
    assert [r["url"] for r in rows] == requested, "one row per input, in order"
    for row in rows:
        assert set(row) >= ROW_KEYS, f"{row['url']} lacks {ROW_KEYS - set(row)}"
        assert row["status"] in {"ok", "failed"}
        if row["status"] == "ok":
            assert row["category"] is not None and row["error"] is None
            assert row["error_code"] is None
            assert row["categories"], "a classified row lists its categories"
        else:
            assert row["category"] is None
            assert row["error"] and row["error_code"], row
            assert row["categories"] == []
        if row["status"] == "ok":
            assert row["date_time_collected"], (
                "a classified page says when it was fetched"
            )
        if row["date_time_collected"] is not None:
            datetime.fromisoformat(row["date_time_collected"])
    failed = [r for r in rows if r["status"] == "failed"]
    assert report["total"] == len(rows)
    assert report["classified"] == len(rows) - len(failed)
    assert report["failed"] == len(failed)
    assert report["by_reason"] == dict(Counter(r["error_code"] for r in failed))
    assert report["missing"] == [r["url"] for r in failed]
    assert report["by_stage"] == dict(Counter(r["stage"] for r in failed))
    ok = [r for r in rows if r["status"] == "ok"]
    assert report["by_source"] == dict(Counter(r["source"] or "live" for r in ok))
    return rows


ALL = [name for name in PAGES if "/" not in name]


@pytest.mark.parametrize(
    "call",
    [
        lambda c, d: c.classify(d),
        lambda c, d: c.classify(d, use_screenshots=True),
        lambda c, d: c.classify_by_text(d),
        lambda c, d: c.classify_by_images(d),
    ],
    ids=["text", "combined", "classify_by_text", "classify_by_images"],
)
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_every_path_keeps_the_row_contract(web, call, batch):
    classifier, _ = web
    domains = ALL * 2 if batch else ALL  # more than the batch size takes the batch path
    first = _check(call(classifier, domains), domains)
    again = _check(call(classifier, domains), domains)  # now from the cache
    for a, b in zip(first, again, strict=True):
        assert (a["category"], a["status"], a["source"], a["snapshot_timestamp"]) == (
            b["category"],
            b["status"],
            b["source"],
            b["snapshot_timestamp"],
        ), f"cache hit changed {a['url']}"


def test_rows_say_what_happened(web):
    classifier, _ = web
    rows = {r["url"]: r for r in _check(classifier.classify(ALL), ALL)}
    assert rows["news.example"]["category"] == "news"
    assert rows["dead.example"]["error_code"] == "dns_error"
    assert rows["thin.example"]["error_code"] == "thin_content"
    assert rows["boom.example"]["status"] == "failed"
    assert "model forward failed" in rows["boom.example"]["error"]
    assert rows["old.example"]["source"] == "archive"
    assert rows["old.example"]["snapshot_timestamp"] == "20100101041727"


def test_a_cache_hit_keeps_the_original_provenance(web):
    classifier, fetcher = web
    first = classifier.classify(["old.example"])["results"][0]
    calls = fetcher.calls
    again = classifier.classify(["old.example"])["results"][0]
    assert fetcher.calls == calls, "second call should come from the cache"
    for key in ("source", "snapshot_timestamp", "date_time_collected"):
        assert again[key] == first[key], key


def test_screenshot_only_page_is_classified_by_combined(web):
    classifier, _ = web
    row = _check(
        classifier.classify(["thin.example"], use_screenshots=True), ["thin.example"]
    )[0]
    assert row["status"] == "ok" and row["category"] == "news"
    assert row["text_path"] is None or row["text_path"]


def test_duplicate_inputs_get_one_row_each_in_order(web):
    classifier, _ = web
    requested = ["news.example", "news.example", "shop.example"]
    rows = _check(classifier.classify(requested), requested)
    assert [r["category"] for r in rows] == ["news", "news", "shopping"]


def test_classify_domains_combined_uses_screenshots(web, tmp_path):
    rows = classify_domains(
        ["thin.example"], method="combined", cache_dir=str(tmp_path)
    )
    row = _check(rows, ["thin.example"])[0]
    assert row["status"] == "ok", "combined should answer from the screenshot"


def test_collection_timestamps_parse(web):
    classifier, _ = web
    collection = classifier.collect_content(ALL)
    datetime.fromisoformat(collection["timestamp"])
    for entry in collection["domains"]:
        datetime.fromisoformat(entry["date_time_collected"])


def test_fake_web_is_not_empty():
    """The parametrized checks must have rows to check."""
    assert len(ALL) >= 6
    assert asyncio.run(FakeFetcher().fetch_batch([], [])) == []


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_two_pages_of_one_site_are_classified_separately(web, batch):
    classifier, _ = web
    pages = ["https://site.example/news", "https://site.example/shop?page=2"]
    requested = pages + (ALL * 2 if batch else [])  # over the batch size of 10
    for _ in range(2):  # cold, then from the cache
        rows = {r["url"]: r for r in _check(classifier.classify(requested), requested)}
        assert rows[pages[0]]["category"] == "news"
        assert rows[pages[1]]["category"] == "shopping"
        assert rows[pages[0]]["text_path"] != rows[pages[1]]["text_path"]


def test_a_failed_screenshot_keeps_the_text(web):
    """Text that loaded is all text classification needs; only the image path fails."""
    classifier, fetcher = web
    page = ["noshot.example"]
    text = _check(classifier.classify(page), page)[0]
    assert text["category"] == "shopping"
    image = _check(classifier.classify_by_images(page), page)[0]
    assert image["error_code"] == "missing_screenshot"
    combined = _check(classifier.classify(page, use_screenshots=True), page)[0]
    assert combined["category"] == "shopping"
    # Only a complete fetch is a cache hit. A partial one is retried, like a thin
    # page, rather than cached as permanently missing its screenshot.
    calls = fetcher.calls
    _check(classifier.classify(page), page)
    assert fetcher.calls == calls + 1


def test_one_bad_screenshot_does_not_switch_the_image_model_off(web):
    classifier, _ = web
    rows = {
        r["url"]: r for r in _check(classifier.classify(ALL, use_screenshots=True), ALL)
    }
    assert rows["boom.example"]["status"] == "failed"
    assert "image" in rows["news.example"]["modalities"]


def test_a_repeated_input_is_one_observation(web):
    """Inputs naming one page are fetched once per call and share that answer.

    Before, the single path fetched each occurrence and the batch path fetched once,
    so `[a, a]` with a flaky page reported failed/ok on one path and failed/failed
    on the other, and could pair either row with either fetch.
    """
    classifier, fetcher = web
    real = PAGES["news.example"]
    PAGES["news.example"] = {"fail": "timeout"}
    try:
        for requested in (["news.example", "news.example"], ["news.example"] + ALL * 2):
            calls = fetcher.calls
            rows = _check(classifier.classify(requested, use_cache=False), requested)
            news = [r for r in rows if r["url"] == "news.example"]
            assert {r["error_code"] for r in news} == {"timeout"}
            assert fetcher.calls - calls == len(set(requested))
    finally:
        PAGES["news.example"] = real


def test_two_spellings_of_one_page_both_get_its_answer(web):
    classifier, _ = web
    requested = ["news.example", "https://news.example", *ALL * 2]  # batch path
    rows = _check(classifier.classify(requested), requested)
    assert rows[0]["category"] == rows[1]["category"] == "news"


def test_a_cache_write_failure_fails_that_page_only(web, tmp_path):
    classifier, _ = web
    _check(classifier.classify(ALL), ALL)
    html = tmp_path / "html" / "news.example.html"
    html.chmod(0o444)
    try:
        rows = {
            r["url"]: r for r in _check(classifier.classify(ALL, use_cache=False), ALL)
        }
    finally:
        html.chmod(0o644)
    assert rows["news.example"]["status"] == "failed"
    assert "cache" in rows["news.example"]["error"]
    assert rows["shop.example"]["status"] == "ok"


def test_replaying_a_collection_returns_complete_rows(web, tmp_path):
    classifier, _ = web
    collection = classifier.collect_content(ALL)
    out = tmp_path / "out.json"
    rows = classifier.classify_from_collection(
        collection, method="text", output_file=str(out)
    )
    saved = json.loads(out.read_text())
    _check({"results": rows, "report": saved["report"]}, ALL)
    assert saved["results"] == rows


def test_a_trailing_slash_is_a_different_page(web):
    classifier, _ = web
    pages = ["site.example/catalog", "site.example/catalog/"]
    rows = _check(classifier.classify(pages), pages)
    assert [r["category"] for r in rows] == ["news", "shopping"]


def test_combined_pairs_each_page_with_its_own_screenshot(web):
    classifier, _ = web
    pages = ["gallery.example/a", "gallery.example/b"]
    rows = _check(classifier.classify(pages, use_screenshots=True), pages)
    assert [r["category"] for r in rows] == ["news", "shopping"]


@pytest.mark.parametrize("path", ["single", "batch"])
def test_a_corrupt_fetch_record_is_a_cache_miss(web, tmp_path, path):
    classifier, fetcher = web
    requested = ALL if path == "single" else ALL * 2
    _check(classifier.classify(requested), requested)
    for record in (tmp_path / "pages").glob("*.json"):
        record.write_text("{truncated", encoding="utf-8")
    calls = fetcher.calls
    rows = _check(classifier.classify(requested), requested)
    assert fetcher.calls > calls, "a corrupt record is refetched"
    assert rows[ALL.index("news.example")]["category"] == "news"


def test_a_refresh_that_cannot_update_the_cache_leaves_it_consistent(web, tmp_path):
    """The old record must never describe files from a newer fetch."""
    classifier, _ = web
    page = ["old.example"]
    assert _check(classifier.classify(page), page)[0]["source"] == "archive"
    (shot,) = (tmp_path / "images").glob("old.example*.png")
    before = shot.read_bytes()
    archived = PAGES["old.example"]
    PAGES["old.example"] = {"text": _words("shopping"), "looks": "shopping"}
    pages = tmp_path / "pages"
    pages.chmod(0o555)
    try:
        refreshed = _check(classifier.classify(page, use_cache=False), page)[0]
    finally:
        pages.chmod(0o755)
        PAGES["old.example"] = archived
    assert refreshed["status"] == "failed" and "cache" in refreshed["error"]
    cached = _check(classifier.classify(page), page)[0]
    assert (cached["source"], cached["category"]) == ("archive", "news")
    assert shot.read_bytes() == before


def test_a_refresh_with_less_content_drops_the_old_html(web, tmp_path):
    classifier, _ = web
    page = ["news.example"]
    _check(classifier.classify(page), page)
    assert list((tmp_path / "html").glob("news.example*"))
    full = PAGES["news.example"]
    PAGES["news.example"] = {"text": "hello there"}  # now renders almost nothing
    try:
        row = _check(classifier.classify(page, use_cache=False), page)[0]
    finally:
        PAGES["news.example"] = full
    assert row["error_code"] == "thin_content"
    assert not list((tmp_path / "html").glob("news.example*")), "stale HTML kept"


def test_a_collection_replays_from_wherever_it_was_saved(web, tmp_path):
    """The README's collect-then-classify example, with the two in different places.

    Paths in a collection are relative to the collector's cache_dir; replay resolved
    them against the classifier's, and the two defaults differed (data/ and cache/),
    so the documented example found no files.
    """
    from piedomains import DataCollector

    classifier, _ = web
    collection = DataCollector(cache_dir=str(tmp_path / "elsewhere")).collect_batch(ALL)
    rows = classifier.classify_from_collection(collection, method="text")
    assert rows[ALL.index("news.example")]["category"] == "news"
    combined = classifier.classify_from_collection(collection, method="combined")
    assert combined[ALL.index("news.example")]["category"] == "news"


@pytest.mark.parametrize(
    "pages",
    [
        ["spa.example/#/news", "spa.example/#/shop"],
        ["plain.example", "http://plain.example"],
    ],
)
def test_pages_that_differ_by_fragment_or_scheme_stay_apart(web, pages):
    classifier, _ = web
    together = _check(classifier.classify(pages), pages)
    assert [r["category"] for r in together] == ["news", "shopping"]
    cached = _check(classifier.classify(pages), pages)
    assert [r["category"] for r in cached] == ["news", "shopping"]


def test_spellings_of_the_root_are_one_fetch(web):
    classifier, fetcher = web
    pages = ["news.example", "https://news.example/", "https://NEWS.example"]
    calls = fetcher.calls
    rows = _check(classifier.classify(pages, use_cache=False), pages)
    assert fetcher.calls - calls == 1
    assert {r["category"] for r in rows} == {"news"}


def test_an_unparseable_input_fails_alone(web):
    classifier, _ = web
    with patch.dict(PAGES, {"[::1": {"fail": "invalid_url"}}):
        pages = ["[::1", "news.example"]
        rows = _check(classifier.classify(pages), pages)
    assert [r["status"] for r in rows] == ["failed", "ok"]


def test_a_hand_built_entry_named_by_domain_keeps_its_name(web, tmp_path):
    classifier, _ = web
    collection = classifier.collect_content(["news.example"])
    entry = {k: v for k, v in collection["domains"][0].items() if k != "url"}
    rows = classifier.classify_from_collection(
        {**collection, "domains": [entry]}, method="text"
    )
    assert (rows[0]["url"], rows[0]["category"]) == ("news.example", "news")


def test_a_collection_replays_from_another_working_directory(
    web, tmp_path, monkeypatch
):
    from piedomains import DataCollector

    classifier, _ = web
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    collection = DataCollector(cache_dir="captures").collect(["news.example"])
    monkeypatch.chdir(tmp_path / "b")
    for method in ("text", "combined"):
        rows = classifier.classify_from_collection(collection, method=method)
        assert rows[0]["category"] == "news", method


def test_nothing_fetched_needs_no_model(web):
    classifier, _ = web
    with patch(
        "piedomains.image.ImageClassifier.load_models",
        side_effect=RuntimeError("checkpoint unavailable"),
    ):
        rows = _check(classifier.classify_by_images(["dead.example"]), ["dead.example"])
    assert rows[0]["error_code"] == "dns_error"


def test_host_case_does_not_change_the_cache_file(tmp_path):
    from piedomains import DataCollector

    collector = DataCollector(cache_dir=str(tmp_path))
    assert collector._paths("news.example/markets") == collector._paths(
        "https://NEWS.example/markets"
    )


def test_a_moved_collection_still_replays(web, tmp_path):
    import shutil

    from piedomains import DataCollector

    classifier, _ = web
    first = DataCollector(cache_dir=str(tmp_path / "old")).collect(
        ["news.example"], collection_id="saved"
    )
    assert first["domains"][0]["fetch_success"]
    shutil.move(tmp_path / "old", tmp_path / "new")
    collection = DataCollector(cache_dir=str(tmp_path / "new")).load_collection("saved")
    for method in ("text", "combined"):
        rows = classifier.classify_from_collection(collection, method=method)
        assert rows[0]["category"] == "news", method


def test_copied_metadata_still_finds_the_original_files(web, tmp_path):
    import shutil

    from piedomains import DataCollector

    classifier, _ = web
    DataCollector(cache_dir=str(tmp_path / "a")).collect(
        ["news.example"], collection_id="saved"
    )
    other = DataCollector(cache_dir=str(tmp_path / "b"))
    shutil.copy(
        tmp_path / "a" / "metadata" / "collection_saved.json", other.metadata_dir
    )
    collection = other.load_collection("saved")
    assert classifier.classify_from_collection(collection)[0]["category"] == "news"
    assert other.list_collections()[0]["config"]["cache_dir"] == str(
        (tmp_path / "a").resolve()
    )


def test_list_collections_follows_a_moved_cache(web, tmp_path):
    import shutil

    from piedomains import DataCollector

    DataCollector(cache_dir=str(tmp_path / "old")).collect(
        ["news.example"], collection_id="saved"
    )
    shutil.move(tmp_path / "old", tmp_path / "new")
    listed = DataCollector(cache_dir=str(tmp_path / "new")).list_collections()
    assert listed[0]["config"]["cache_dir"] == str((tmp_path / "new").resolve())


def test_an_upper_case_scheme_is_a_scheme(web):
    classifier, _ = web
    pages = ["HTTPS://news.example"]
    row = _check(classifier.classify(pages), pages)[0]
    assert (row["domain"], row["category"]) == ("news.example", "news")


def test_a_moved_cache_with_a_lost_file_fails_only_that_row(web, tmp_path):
    import shutil

    from piedomains import DataCollector

    classifier, _ = web
    saved = DataCollector(cache_dir=str(tmp_path / "old")).collect(
        ["news.example", "shop.example"], collection_id="saved"
    )
    shutil.move(tmp_path / "old", tmp_path / "new")
    (tmp_path / "new" / saved["domains"][1]["image_path"]).unlink()
    collection = DataCollector(cache_dir=str(tmp_path / "new")).load_collection("saved")
    rows = classifier.classify_from_collection(collection, method="combined")
    assert rows[0]["category"] == "news"
    assert rows[1]["category"] == "shopping"  # its text survives


def test_a_relative_record_replays_from_the_loading_directory(
    web, tmp_path, monkeypatch
):
    """Collections saved by 0.16.0 recorded cache_dir as given, e.g. "captures"."""
    import json

    from piedomains import DataCollector

    classifier, _ = web
    monkeypatch.chdir(tmp_path)
    collector = DataCollector(cache_dir="captures")
    collector.collect(["news.example"], collection_id="saved")
    record = collector.metadata_dir / "collection_saved.json"
    data = json.loads(record.read_text())
    data["config"]["cache_dir"] = "captures"
    record.write_text(json.dumps(data))
    collection = collector.load_collection("saved")
    assert classifier.classify_from_collection(collection)[0]["category"] == "news"


def test_the_fetcher_reads_an_upper_case_scheme():
    from piedomains.fetchers import with_scheme

    assert with_scheme("HTTPS://paper.example/news") == "https://paper.example/news"
    assert with_scheme("Http://a.example") == "http://a.example"
    assert with_scheme("a.example") == "https://a.example"
    other = "ftp://a.example"  # not http(s): treated as a bare host, like any input
    assert with_scheme(other) == "https://" + other


def test_copied_metadata_prefers_its_own_capture(web, tmp_path):
    """Another cache may hold a different capture of the same page."""
    import shutil

    from piedomains import DataCollector

    classifier, _ = web
    DataCollector(cache_dir=str(tmp_path / "a")).collect(
        ["shop.example"], collection_id="saved"
    )
    other = DataCollector(cache_dir=str(tmp_path / "b"))
    shutil.copytree(tmp_path / "a" / "html", other.html_dir, dirs_exist_ok=True)
    for f in other.html_dir.iterdir():
        f.write_text(f"<html><body><p>{_words('news')}</p></body></html>")
    shutil.copy(
        tmp_path / "a" / "metadata" / "collection_saved.json", other.metadata_dir
    )
    collection = other.load_collection("saved")
    row = classifier.classify_from_collection(collection, method="text")[0]
    assert row["category"] == "shopping"


def test_copied_relative_metadata_finds_files_from_the_working_directory(
    web, tmp_path, monkeypatch
):
    import json
    import shutil

    from piedomains import DataCollector

    classifier, _ = web
    monkeypatch.chdir(tmp_path)
    first = DataCollector(cache_dir="captures")
    first.collect(["news.example"], collection_id="saved")
    record = first.metadata_dir / "collection_saved.json"
    data = json.loads(record.read_text())
    data["config"]["cache_dir"] = "captures"
    other = DataCollector(cache_dir="catalog")
    (other.metadata_dir / record.name).write_text(json.dumps(data))
    shutil.rmtree(tmp_path / "catalog" / "html", ignore_errors=True)
    collection = other.load_collection("saved")
    assert classifier.classify_from_collection(collection)[0]["category"] == "news"
