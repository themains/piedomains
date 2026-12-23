# AGENTS.md

Guidance for coding agents working in this repository.

## Commands

This repo follows the **py-canon** fleet standard and uses `uv` for everything.

```bash
uv sync --all-groups          # set up
uv run pytest tests/ -v       # all tests
uv run pytest tests/ -m "not ml and not archive"   # offline only
uv run pytest tests/ -m archive                    # hits live archive.org

uv run ruff check .           # lint  (the only linter; no black/isort/flake8)
uv run ruff format .          # format
uv run pyright                # types (the only type checker; no mypy)
uv run pydoclint --config pyproject.toml src/      # docstring/signature match
uvx zizmor --min-severity high .github/workflows/  # workflow security
uvx preen check --strict      # fleet conformance
```

`pydoclint` and the docs `doctest` builder both run in CI and are easy to forget
locally — run them before claiming a change is green.

Docs:

```bash
uv run sphinx-build -W -b html docs _site    # warnings are errors in CI
uv run sphinx-build -b doctest docs _doctest
```

## Architecture

Packages under `src/piedomains/`, one per pipeline stage.

The package follows the pipeline: an input becomes a URL, the URL is fetched safely,
the page is reduced to what the models read, and the models classify it.

| Module | Role |
|---|---|
| `urls.py` | Input → URL and domain: scheme and host normalized (`idna`), the rest kept as typed |
| `fetch/base.py` | `FetchResult`, `BaseFetcher`: settings, address guard, politeness, archive fallback |
| `fetch/live.py` | `PlaywrightFetcher` — live pages through headless Chromium |
| `fetch/archive.py` | `ArchiveFetcher` — archive.org via `wayback` |
| `fetch/commoncrawl.py` | `CommonCrawlFetcher` — last fallback after archive.org, via `cdx-toolkit`; text only, paced per Common Crawl's FAQ |
| `fetch/politeness.py` | robots.txt via `protego`, per-host throttle, honest UA |
| `fetch/netsafety.py` | stdlib `ipaddress` address guard; see its docstring for what it cannot cover |
| `fetch/blocking.py` | Bot-wall and thin-page detection |
| `fetch/content_checks.py` | Refuse what is not a web page, from the URL and from the browser's response |
| `fetch/consent.py` | Answer cookie/consent pop-ups with vendored DuckDuckGo autoconsent (reject); mark notices it cannot answer. Refresh with `scripts/update_autoconsent.py` |
| `collection.py` | `DataCollector` — cache-first fetch of HTML and screenshots |
| `extract/text.py` | The live HTML→text cleaner |
| `extract/screenshot.py` | `resize_for_model` — the **one** screenshot transform every path shares |
| `classify/text.py` / `classify/image.py` | Transformers inference paths (mmBERT / SigLIP 2) |
| `classify/fusion.py` | Combining the text and image predictions |
| `classify/labels.py` | `top_labels` (multi-label) and `project` (map a checkpoint onto the current space) |
| `classify/taxonomy.py` | How raw Shallalist categories map onto the label set |
| `classify/constants.py` | The categories |
| `classify/checkpoints.py` | The files beside the weights: label order, calibration, fusion weights |
| `llm/` | litellm-based classification (`llm/classifier.py`) |
| `api.py` | `DomainClassifier` facade; `_run` collects, classifies, annotates, reports |
| `inputs.py` | Argument checks shared by the facade, collector and fetchers |
| `outcomes.py` | `Stage`/`ErrorCode` taxonomy and run-report builder |
| `config.py` | Typed settings (pydantic-settings) |
| `logs.py` | Logging, with JSON output and a bound `run_id` |
| `cli.py` | `classify_domains` console script |
| `training/` | Scripts behind every published number; `training/splits.py` makes splits a pure function of the domain |

### Return shape

`classify()`, `classify_by_text()` and `classify_by_images()` return
`{"results": [...], "report": {...}}` — **not** a bare list. Every row carries
`status`, `stage`, `error_code` and `retryable`; the report gives counts by
reason and stage plus `missing`, the domains that produced nothing. Results are
reconciled against the requested list, so a domain the pipeline drops still
appears.

### Archive.org

Uses the `wayback` library (CDX + Memento), not hand-rolled availability-API
calls. Text is fetched with `Mode.original` (`id_`) — raw capture, no browser
needed. Screenshots render the `if_` URL, which hides the Wayback toolbar but
keeps archived CSS/images. Only `statuscode:200` captures are used, and the
realized capture is reported as `snapshot_timestamp`. The cache key includes the
archive date.

## Categories

**44** categories, defined in `classify/constants.py`. `piedomains.classify.constants.classes` is
the source of truth. Two of them are not topics: `parked` and `unavailable` mean
the domain resolves but there is no site.

The set is **deliberately not mutually exclusive** — four questions share one
vocabulary (status, topic, risk, what-a-site-*is*), and error rate tracks the
axis: status ~1%, topic ~15%, risk ~21%, form ~31%. `classify()` therefore
returns a `categories` list alongside the argmax. That lifts the chance of
reporting the right label from 81.8% to 87.3% at 1.30 labels per domain — **read
that as recall**, since the gold is single-label and nothing establishes whether
a second label is correct.

## Model state — read before trusting any accuracy number

Both checkpoints are Hub-hosted and unpinned, so `soodoku/piedomains-{text,image}`
is what ships.

- **Text: accuracy 0.818, macro-F1 0.758** over 44 classes, temperature 1.248,
  ECE 0.049 → 0.017. Replaced the TensorFlow model that measured 0.267/0.191.
- **Image: accuracy 0.501, macro-F1 0.370** over **39** classes — no `parked`,
  `unavailable`, `library`, `military` or `homestyle`, because the screenshot
  corpus was captured in 2022 and predates those labels. Replaces a model whose
  honest figure was 0.429. Screenshots are simply weaker than text; prefer text
  when you have it.
- Backbone choice was measured, not assumed: SigLIP 2 beat ViT-base-in21k on
  this corpus **0.531/0.397 vs 0.335/0.140**.

**Fusion does not help, and this is now settled.** On 1,604 paired domains the
fitted text weight is 0.986 — the image model carries 1.4% of the decision and
the best variant by macro-F1 changes *zero* predictions (McNemar p=1.000).
Stacking buys 0.6pp of accuracy while losing 1.1pp of macro-F1, p=0.25. So
`classify(use_screenshots=True)` falls back to text and screenshot
classification stays opt-in; `fusion.json` is deliberately **not** published.

Re-check it locally with `data/fusion-corpus` (8,825 held-out screenshots, 86 MB,
exported by the image kernel) — it no longer needs a Kaggle session.

**Known defect — `drugs` absorbs retail.** Only 28% of the 672 `drugs` training
documents mention any drug or pharmacy term (vs 4% of `shopping`); the rest are
expired pharmacy domains recycled into SEO spam, plus parked and dead pages the
extraction missed. Live: `walmart.com` → drugs 0.56, `zappos.com` → drugs 0.40,
and `drugs` is top-2 for four of five retailers tested. This is a labeling
problem, not a data-volume one.

**Weak classes are incoherent, not starved.** Training volume does not predict
per-class F1 in this corpus:

| class | train n | F1 |
|---|---|---|
| `military` | 93 | **0.800** |
| `weapons` | 161 | 0.837 |
| `cooking` | 196 | 0.880 |
| `library` | 96 | 0.333 |
| `urlshortener` | 158 | 0.154 |
| `socialnet` | 217 | 0.372 |
| `shopping` | **1,337** | **0.453** |

`military` at 93 documents beats `shopping` at 1,337. What separates them is
whether the class names one recognizable thing: `shopping` says what a site
*does* while competing against topics, and `urlshortener` is a redirect stub with
almost no page to read. So the remedy for a weak class is a cleaner definition,
not more documents — and a small coherent class is a perfectly good outcome.

Do not use `--min-docs` as evidence that a class is unviable; it is a CLI default,
not a measurement.

Do not add accuracy claims to docs without a measured number.

## Measuring a pipeline change

Fetching and extraction changes are judged on one live set, the same way each time:

```bash
uv run python -m piedomains.training.evaluate --labels tests/eval/ut1_tranco.csv \
    --method text --no-cache --cache-dir cache/eval-<change> --out <change>.json
```

- Run it twice without the change: the label changes between those two runs are the
  noise floor of a live fetch. A change counts only if it beats that.
- Report overall accuracy and the `adult` row's precision and recall. Adult content
  is unambiguous, so adult misses point at the pipeline rather than the model.
- Name the failure bucket a change targets and how many rows are in it, before the
  change is written.
- `tests/eval/ut1_reviewed.csv` lists rows removed because the site no longer is
  what UT1 says. Review a whole class by that file's rule, never only the misses.

## Versioning

The **git tag is the version** (`uv-dynamic-versioning`); no version strings in
source, and `__version__` comes from `importlib.metadata`. Tags stop at v0.3.2
for 0.4.0–0.5.0 because those were published by manual `workflow_dispatch`; the
baseline was re-established at `v0.6.0`.

Publishing runs from `release.yml` on a pushed `v*` tag (the `pypi` environment).
PyPI's trusted publisher is keyed to that filename, because OIDC claims name the
workflow file, so renaming it breaks trusted publishing.

## Conventions

- No backward-compatibility shims unless explicitly asked for.
- Model artifacts under `src/piedomains/model/shallalist/` are gitignored (491MB,
  downloaded on first use); the isotonic `calibrate/` files are tracked.
- Tests are unittest-style; `tests/**` per-file-ignores in `pyproject.toml`
  cover the resulting ruff idioms.
