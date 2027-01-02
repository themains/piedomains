<!-- py-canon:title:start -->
# piedomains: what is this website about?
<!-- py-canon:title:end -->

Guess what a website is about from its homepage.

[![CI](https://github.com/themains/piedomains/actions/workflows/ci.yml/badge.svg)](https://github.com/themains/piedomains/actions/workflows/ci.yml)
[![PyPI Version](https://img.shields.io/pypi/v/piedomains.svg)](https://pypi.org/project/piedomains)
[![Downloads](https://pepy.tech/badge/piedomains)](https://pepy.tech/project/piedomains)
[![Documentation](https://img.shields.io/badge/docs-github.io-blue)](https://themains.github.io/piedomains/)
[![Text model](https://img.shields.io/badge/%F0%9F%A4%97-text%20model-yellow)](https://huggingface.co/gojiberries/piedomains-text)
[![Image model](https://img.shields.io/badge/%F0%9F%A4%97-image%20model-yellow)](https://huggingface.co/gojiberries/piedomains-image)

Give it a list of domains. It fetches each homepage, reads the text, and returns
one of 44 categories with a calibrated probability.

```python
from piedomains import DomainClassifier

classifier = DomainClassifier()
run = classifier.classify(["nytimes.com", "wikipedia.org"])

for r in run["results"]:
    if r["status"] == "ok":
        print(f"{r['domain']:16s} {r['category']:10s} {r['confidence']:.3f}")
    else:
        print(f"{r['domain']:16s} failed: {r['error_code']}")

# nytimes.com      news       0.998
# wikipedia.org    library    0.592
```

A domain that could not be fetched comes back with `category` set to `None` and
a reason in `error_code`, so check `status` before reading a label. Homepages
change, so the exact probabilities move a little between runs.

## Install

```bash
pip install piedomains
```

Python 3.14 or newer. Model weights download from
Hugging Face on first use and cache locally. Each release loads the versions it was
tested with; to load another, name a Hugging Face commit, tag or branch:

```python
from piedomains.config import configure

configure(text_revision="main", image_revision="main")  # the newest published
```

Live pages render in headless Chromium. Install it once, and again after an upgrade
that brings a new Playwright, because each Playwright version runs only its own
Chromium build:

```bash
python -m playwright install chromium
```

Use the Python that has piedomains: a `playwright` command from somewhere else can
install the wrong build. If the browser is missing, live pages fail with the code
`browser_missing` and the command to run.

The text of archived pages comes over plain HTTP. Only their screenshots need the
browser; without it, text classification of archived pages still works.

## What you get back

Every call returns per-domain rows and a run report. One row:

```python
run = classifier.classify(["nytimes.com"])
row = run["results"][0]
```

```json
{
  "domain": "nytimes.com",
  "category": "news",
  "confidence": 0.998,
  "categories": [{"category": "news", "probability": 0.998}],
  "raw_predictions": {"news": 0.998, "webmail": 0.001, "...": "all 44"},
  "model_used": "text/shallalist_ml",
  "source": "live",
  "snapshot_timestamp": null,
  "status": "ok",
  "stage": "infer",
  "error_code": null,
  "retryable": false
}
```

`category` is the argmax and `confidence` is its probability.

The label set is not mutually exclusive. `shopping` says what a site does,
`automobile` says what it is about, and a car dealership is honestly both, so
`categories` reports every label above a probability floor. Most domains get one
label and ambiguous ones get several:

```
nytimes.com      news 0.998
wikipedia.org    library 0.592, searchengines 0.223
nasa.gov         automobile 0.168, military 0.122
```

Reporting the runners-up raises the chance of covering the right answer. Whether
any particular runner-up is itself correct is not something the evaluation data
can answer, because its gold labels are single-label. Treat the extra labels as
candidates, not findings.

## How well does it work

Depends on the domain, and the honest answer is that this is not settled.

The `nasa.gov` row above is the useful example. The top label is `automobile` at
0.168, which is wrong, and so is the runner-up. Low confidence is doing its job
there, and a caller reading `confidence` would have known not to trust it.

There are two numbers, and they disagree. On documents held out of its own
training corpus, the shipped text checkpoint reports 0.818 accuracy and 0.758
macro-F1. On 155 popular domains carrying independent human labels from Curlie,
the previous checkpoint agreed 0.543 of the time.

Part of that gap is real. Held-out documents share the training distribution and
its labeling conventions, so the first number is an in-distribution ceiling
rather than what an arbitrary crawl will give you. But the gap is not all
generalization loss, because the two taxonomies have never been reconciled. A
site Curlie files under Reference and this model calls `library` is scored as a
disagreement under a hand-written mapping nobody has audited, and the same goes
for every boundary the two schemes draw differently. Until the taxonomies are
reconciled and the labeled set is itself audited, both numbers are weak evidence
about accuracy on your data.

What is worth acting on is that quality is very uneven across the 44 classes.
The text checkpoint reports F1 of 0.99 on `parked` and 0.97 on `science` and
`religion`, against 0.15 on `urlshortener`, 0.33 on `library`, 0.37 on
`socialnet`, and 0.45 on `shopping`. If the categories you care about are in the
second group, measure before trusting.

Read any of this back from the pinned checkpoint rather than taking it here:

```python
import json
from huggingface_hub import hf_hub_download
from piedomains.classify.text import DEFAULT_TEXT_MODEL, DEFAULT_TEXT_REVISION

path = hf_hub_download(
    DEFAULT_TEXT_MODEL, "test_metrics.json", revision=DEFAULT_TEXT_REVISION
)
metrics = json.load(open(path))
print(metrics["accuracy"], metrics["per_class"]["urlshortener"]["f1"])
```

Confidence is a temperature-scaled probability rather than a raw softmax, so it
is meaningful enough to threshold on. The training corpus is overwhelmingly
English, and non-English pages score measurably worse.

## Knowing what failed

A long domain list never fails silently. Each row carries a `status`, the `stage`
it reached, and a stable `error_code`, and the report aggregates them:

```python
run = classifier.classify(open("domains.txt").read().split())
print(run["report"])
```

```json
{
  "run_id": "69c9c2e30071",
  "started_at": "2026-08-20T17:57:03.348685+00:00",
  "finished_at": "2026-08-20T17:57:07.854997+00:00",
  "elapsed_ms": 4506,
  "total": 7,
  "classified": 6,
  "failed": 1,
  "by_reason": {"dns_error": 1},
  "by_stage": {"fetch": 1},
  "by_source": {"live": 6},
  "missing": ["this-domain-does-not-exist-9z8x7.com"]
}
```

Retry only what is worth retrying:

```python
retry = [r["url"] for r in run["results"] if r.get("retryable")]
```

`error_code` is a closed set of 23 values, safe to group on: `invalid_domain`,
`dns_error`, `private_address`, `connection_error`, `tls_error`, `timeout`,
`http_error`, `robots_blocked`, `content_type_rejected`, `content_too_large`,
`browser_missing`, `no_archive_snapshot`, `archive_rate_limited`, `empty_text`,
`missing_input_path`, `missing_screenshot`, `model_load_error`, `model_error`,
`llm_error`, `bot_blocked`, `thin_content`, `cannot_classify`, `unknown`.
`cannot_classify` means the live site failed and neither archive.org nor Common
Crawl has a capture to fall back on; `unknown` is a failure no other code describes.

## Command line

```bash
classify_domains --file domains.txt --report run-report.json
```

```
6/7 classified, 1 failed (run c6cd40c446d9)
  cannot_classify: 1
  no result for: this-domain-does-not-exist-9z8x7.com
wikipedia.org                          ok      library      0.592
github.com                             ok      downloads    0.310
nytimes.com                            ok      news         0.998
this-domain-does-not-exist-9z8x7.com   failed  None         n/a     cannot_classify
etsy.com                               ok      shopping     0.179
espn.com                               ok      gamble       0.328
nasa.gov                               ok      automobile   0.168
```

The counts go to stderr and the rows to stdout, so they redirect separately.
Exit status is 1 if any domain failed. `--output json` emits the full run object
instead. `--method` takes `text` (the default), `images`, or `combined`.
`--archive-date YYYYMMDD` classifies an archived snapshot instead of the live
page.

For pipelines, opt into JSON logs. Every record carries the `run_id`, so logs
join against the report, and the closing record repeats the failure counts:

```bash
PIEDOMAINS_LOG_FORMAT=json classify_domains --file domains.txt
```

```json
{"ts": "2026-08-20T10:58:42-0700", "level": "WARNING", "logger": "piedomains",
 "msg": "Failed to fetch data for example.invalid: refused address: dns_error",
 "run_id": "4e9146942d05"}
{"ts": "2026-08-20T10:58:54-0700", "level": "INFO", "logger": "piedomains",
 "msg": "Run 4e9146942d05 finished: 1/2 classified, 1 failed",
 "run_id": "4e9146942d05", "by_reason": {"dns_error": 1}}
```

Any keyword the package logs through `extra=` is promoted to a top-level key, so
records carry more than `msg` where the call site supplies it.

## Bot walls

Roughly one domain in seven serves an anti-bot interstitial rather than a page.
Changing the user-agent does not help, because DataDome and Cloudflare
fingerprint headless Chromium itself. So piedomains detects the interstitial and
refetches the page from archive.org, which already has it. No evasion, and no
challenge page classified as though it were the site.

```python
run = classifier.classify(["etsy.com", "reuters.com", "indeed.com"])
for r in run["results"]:
    print(r["domain"], r["category"], r["source"], r["snapshot_timestamp"])
# etsy.com     shopping   archive  20260820065309
# reuters.com  news       archive  20260816153131
# indeed.com   jobsearch  live     None
```

Which domains hit a wall changes week to week, so `source` is worth reading
rather than assuming. A capture older than `archive_max_age_days` (default 365)
is refused rather than passed off as the live page, and those domains report
`cannot_classify`. Set `archive_fallback=False` and `commoncrawl_fallback=False` to
turn both fallbacks off and have blocked domains report `bot_blocked`.

## Common Crawl

When archive.org has nothing either, the page is looked up in the newest of the
last three [Common Crawl](https://commoncrawl.org/) crawls that has it, through
`cdx-toolkit`, Common Crawl's own client. Those rows report `source="commoncrawl"`
and the capture time in `snapshot_timestamp`. They are text only: Common Crawl
stores pages, not renderings.

Common Crawl is also asked about pages robots.txt keeps us from. Its crawler obeys
robots.txt for itself, so a page it holds it was allowed to take, and reading
Common Crawl's public copy asks nothing of the site.

On the 1,558-domain evaluation set the newest crawl held 531 homepages. Where both
the live fetch and Common Crawl gave a label (443 domains), accuracy was 0.770 on
Common Crawl's copy and 0.777 live, and the two agreed on 96%. On the 49 domains
only Common Crawl could read, accuracy was 0.816.

A lookup takes 10-20 seconds, because the index server is slow. The fallback follows
Common Crawl's [published guidance](https://commoncrawl.org/faq): one lookup at a time
in the process, at least a second apart, with the spacing and slow-down handling
`cdx-toolkit` builds in. Each lookup runs in its own Python process, so a lookup that
outlasts its deadline is killed and no request outlives it. If Common Crawl could not
answer (timeout, refusal, pause), the domain keeps its live verdict (`dns_error`,
`timeout`, `robots_blocked`...) rather than `cannot_classify`, and that verdict's
`retryable` says whether to try again. Each lookup is a child process, so on Windows
it needs the default Proactor event loop. `cdx-toolkit` cannot be pointed at a proxy,
so with `proxy_server` set Common Crawl is not used.

Every limit is a setting (`configure(...)` or `PIEDOMAINS_<NAME>`):

| Setting | Default | What it does |
|---|---|---|
| `commoncrawl_fallback` | `True` | Use Common Crawl at all |
| `commoncrawl_crawls` | 3 | Newest crawls searched; a miss costs about 10 s per crawl, so 1 makes a large batch much faster at some cost in coverage |
| `commoncrawl_timeout` | 120 | Seconds one lookup may take before that domain is skipped |
| `commoncrawl_max_timeouts` | 3 | Lookups in a row that may time out before Common Crawl is paused |
| `commoncrawl_timeout_pause` | 3600 | Seconds of that pause, in this process |
| `commoncrawl_block_pause` | 86400 | Seconds not to ask after a 403, in any process (this one only, with a warning, if the record cannot be written); 0 ignores refusals |

The 24 hours after a 403 follow the FAQ's "If your IP is temporarily blocked, please
wait 24 hours before trying again." The FAQ does not say which status a block returns;
treating 403 as one is our reading. The refusal's time is recorded under
`~/.cache/piedomains/`, so a new process honors it too, and the pause's length is read
from the setting when it is checked, so lowering it applies to a refusal already
recorded.

## Crawling politely

The fetcher reads robots.txt through `protego`, Scrapy's parser, and obeys it
before requesting the page. It throttles per host and bounds concurrency.
Its user-agent names the package and carries a contact URL.

A redirected robots.txt is followed for up to two hops; a longer chain is logged
and read as no file. A redirect the browser follows has already been requested, so
the page it lands on is checked against its own robots.txt afterwards and dropped,
screenshot included, when disallowed. A robots.txt past 500 KiB is read to that
limit. Switch robots.txt off with `configure(obey_robots=False)`.

Robots failures are directional. A 5xx or an unparseable robots body fails
closed, while an unreachable host fails open, so the failure is reported as the
host's, not as a refusal. With the fallbacks on, a domain that does not resolve
is then looked up on archive.org and Common Crawl, and one with no capture reports
`cannot_classify` with the DNS error in `error`.

## Cookie and consent pop-ups

A consent pop-up can cover the screenshot and, on a page with little prose, become
the text the model reads. Before reading a live page the fetcher answers it with
DuckDuckGo's [autoconsent](https://github.com/duckduckgo/autoconsent), set to
reject: it knows about 2,000 consent managers and finds others by their wording and
buttons. A notice it cannot answer, such as a bar with only a close button, is
hidden from the screenshot and left out of the text. `dismiss_consent=False` turns
both off; `consent_timeout_ms` caps the wait for a pop-up being answered.

## Settings

Every setting, with its default and the reason for it, is a field in
[`piedomains/config.py`](https://github.com/themains/piedomains/blob/main/src/piedomains/config.py).
Change one in code, or with an environment variable named `PIEDOMAINS_` plus the
setting in upper case:

```python
from piedomains.config import configure

configure(crawl_delay=2.0, archive_fallback=False)
```

```bash
PIEDOMAINS_CRAWL_DELAY=2 PIEDOMAINS_ARCHIVE_FALLBACK=false classify_domains --file domains.txt
```

An invalid value raises an error, as does a misspelled name in `configure()`. A
misspelled environment variable is ignored.

## Historical analysis

```python
old_run = classifier.classify(["facebook.com"], archive_date="20100101")

from piedomains import DataCollector

collector = DataCollector(archive_date="20050101")
collection = collector.collect_batch(["google.com", "cnn.com"], batch_size=10)
results = classifier.classify_from_collection(collection, method="text")
```

Snapshot discovery and retrieval go through the
[`wayback`](https://github.com/edgi-govdata-archiving/wayback) library. Only
status-200 captures are used, so an archived redirect or 404 is never classified
as if it were content; the domain reports `no_archive_snapshot` instead. The
capture actually used comes back as `snapshot_timestamp`, which is not
necessarily the date you asked for: requesting `20100101` for `cnn.com` yields
`20100101041727`.

Text is fetched raw through Wayback's `id_` playback mode, so there is no
injected Wayback JavaScript, no rewritten URLs, and no browser. Screenshots
render through `if_`, which hides the Wayback toolbar but keeps archived CSS and
images so the page looks as it did.

The cache key includes the archive date, so a live fetch and snapshots from
different years coexist rather than overwriting one another:

```
cache/html/cnn.com.html            # live
cache/html/cnn.com@20050101.html   # 2005 snapshot
cache/html/cnn.com@20150101.html   # 2015 snapshot
```

The cache holds one copy of each page and date. Fetching a page again replaces that
copy. This happens with `use_cache=False`, and whenever the cached copy lacks its HTML
or its screenshot, even if the run needs only the one it has. A page from Common
Crawl is the exception: it never has a screenshot, so it is served without one. A collection saved earlier
points to the same files, so classifying it again reads the new content, with no
warning. To reproduce a result later, give each collection its own `cache_dir`.

archive.org refuses connections for about a minute at a time when it is busy or is
slowing a client down. A batch then pauses, 60 seconds and doubling, and asks about the
same domain again. It stops asking only after archive.org has given no answer at all for
`archive_unavailable_wait` seconds (600 by default), counting the pauses and the time
spent asking; the domains not tried keep their live, retryable verdict and still go to
Common Crawl. The pauses apply to a batch, which `classify()` uses for more than
`batch_size` domains (10 by default) and restarts for each chunk of that size; a
smaller run asks archive.org once per domain. Searches are paced at 24 a minute, the `wayback` library's own
default.

Rate limits, retries, and backoff are configurable through `piedomains.config`:
`archive_max_parallel`, `archive_window_days`, `archive_search_rate`,
`archive_memento_rate`, `archive_retries`, `archive_backoff`, `archive_timeout`,
`archive_unavailable_wait`. Each process paces itself, so running several at once
multiplies the rate archive.org sees.

## Government websites

The [government content classifier](https://huggingface.co/gojiberries/piedomains-government)
scores one saved homepage at a time. Both models ship in the Python package.
The [capture labels](https://huggingface.co/datasets/gojiberries/piedomains-government-labels)
include partitions, sources and later review decisions.
Use extracted text or the original HTML response from a live crawl, Common
Crawl or an archive. Remove archive navigation. Keep the capture date for
comparison with dated domain records. The model sees only page content.
Training used directory membership as a proxy. Older captures and interior
pages have no separate benchmark. A mismatch merits review and cannot
establish a change of ownership or a compromise.
It runs offline and leaves the 44 topic predictions unchanged. A public
hospital, for example, can have a health topic and a government flag.

```python
from pathlib import Path
from piedomains import score_government_html

result = score_government_html(Path("homepage.html").read_bytes())
if result is not None:
    print(result["flag"], result["margin"], result["threshold"])
```

The default model is for US sites. An experimental international model
covers 18 additional countries. It looks for short sequences of letters,
including letters in scripts such as Cyrillic and Japanese.

```python
from piedomains import score_government

text = Path("homepage.txt").read_text(encoding="utf-8")
result = score_government(text, model="international")
```

Both functions accept the same model choice. Pass plain homepage text
including navigation to `score_government` and bytes to `score_government_html`. Both
functions return `None` for insufficient text. A margin at or above the
threshold flags the capture for review. A margin measures resemblance to
government sites in that model’s training sample. It cannot verify ownership or estimate a probability.

After freezing the international model, we checked 450 new addresses across
15 of the 18 countries. The model flagged 152 of 166 readable government
listings and 6 of 143 readable comparison pages. Another 141 addresses
yielded no usable text. Results varied sharply by country. In New Zealand
it flagged only 5 of 14 readable government listings. For countries absent
from training, use the score for exploration only.

On readable US test pages outside .gov, the US model flagged 217 of 238
government listings and 15 of 206 comparison pages. Only 238 of the 509
sampled government addresses yielded usable text. Federal coverage was
particularly weak (6 of 15 readable sites). The reference lists can be stale
or mislabeled. See the [training notes](https://github.com/themains/piedomains/blob/main/src/piedomains/training/README.md#us-government-websites)
for sources, selection and limitations.

## Other ways to classify

Text is the default and the most accurate option available here.

```python
run = classifier.classify_by_text(["news.google.com"])
```

Screenshots are opt-in and weaker. The image checkpoint reports 0.501 accuracy
on its own held-out split against the text checkpoint's 0.818, and lower still
on pages captured from the web as it looks today. Four ways of combining the two
were measured and none was clearly better than text alone, so text is the default
and the ensemble runs only if you ask for it. Reach for screenshots when there is no text to read,
which is the case they exist for.

```python
run = classifier.classify(["github.com"], use_screenshots=True)
run = classifier.classify_by_images(["github.com"])
```

An LLM can classify into your own label set instead of the built-in 44, which is
the escape hatch when the taxonomy here does not fit your question:

```python
classifier.configure_llm(
    provider="openai",
    model="gpt-4o",
    categories=["news", "shopping", "social", "tech"],
)
run = classifier.classify_by_llm(["example.com"])
run = classifier.classify_by_llm(
    ["site.com"], custom_instructions="A marketplace for used goods is shopping."
)
```

You get one row per input, in order, with the same fields as `classify()`.
An answer outside `categories` is a failed row with `llm_error`.
`custom_instructions` can say how to choose, but cannot add a label.

Set `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GOOGLE_API_KEY` in the
environment.

To fetch once and classify several ways, separate collection from inference:

```python
collector = DataCollector()
collection = collector.collect_batch(domains, batch_size=50)
results = classifier.classify_from_collection(collection, method="text")
```

## Categories

44 labels: `adult`, `alcohol`, `automobile`, `cooking`, `dating`, `downloads`,
`drugs`, `education`, `finance`, `fortunetelling`, `forum`, `gamble`, `games`,
`gardening`, `government`, `homestyle`, `hospitals`, `humor`, `imagehosting`,
`isp`, `jobsearch`, `library`, `military`, `movies`, `music`, `news`, `parked`,
`pets`, `politics`, `radiotv`, `realestate`, `religion`, `restaurants`,
`science`, `searchengines`, `shopping`, `socialnet`, `sports`, `travel`,
`unavailable`, `urlshortener`, `weapons`, `webmail`, `wellness`.

`parked` and `unavailable` describe domains with no site behind them.

The set derives from Shallalist, with one rule deciding every case: is the
category visible in the page text? Classes describing how a site is built and
paid for rather than what it says (`adv`, `tracker`, `spyware`, `redirector`)
are gone, because a homepage selling handmade goods reads identically whether or
not its operator runs trackers. See
`piedomains.classify.taxonomy`
for the reasoning on each one.

The taxonomy is the live problem rather than a settled foundation. It does not
line up with Curlie or with the other public schemes, so any number comparing
them rests on a mapping that has not been audited, and some boundaries it draws
are hard to answer from a homepage alone. If you have a labeled set, or an
opinion about where the seams should be, that is the most useful thing you could
contribute.

## Running in a container

```bash
docker build -t piedomains-sandbox .

docker run --rm --memory=2g --cpus=2 --read-only \
  --tmpfs /tmp --tmpfs /var/tmp \
  piedomains-sandbox python -c "
from piedomains import DomainClassifier
run = DomainClassifier().classify(['example.com'])
print(run['results'][0]['category'])
"
```

`examples/sandbox/secure_classify.py` runs a batch under the same constraints.

## Retraining and evaluation

The scripts that built and scored the checkpoints ship with the package:

```bash
classify_domains --training-scripts   # prints where they are installed
```

### Offline batch relabeling

Corpus relabeling can submit asynchronous provider jobs through
[batchlane](https://github.com/gojiplus/batchlane):

```bash
python -m piedomains.training.relabel \
  --data data/prepared-text --out data/relabelled \
  --verdicts data/relabel/verdicts.jsonl \
  --provider openai --model gpt-4o-mini --batch --budget-usd 5
```

`--batch-size` controls documents per prompt. Batchlane sizes and submits the
provider jobs separately. Before submitting, the command requires a priced
model and output-token limit, and checks the estimated total plus a 10% margin
against `--budget-usd`. This is an estimate, not a provider-enforced spending cap.

Exact prompts, document groups, and the accepted cost estimate are saved beside
the verdict file. Resuming reuses that estimate, so a pricing change cannot block
collection of submitted jobs. Keep those sidecars together and rerun the same
command to resume; a changed document or
configuration requires a new verdicts path, even after collection is complete.
`--dry-run` validates an existing snapshot without calling the provider. Partial
collection does not change which requests belong to the saved job.
`--poll-timeout` limits the wait per job;
the receipts remain available for a later invocation. Use one writer per verdict
file. Omitting `--batch` retains synchronous relabeling. Both paths use the same
domain matching, split assignment, abstention rules, and annotation parser.

A failed provider job or request exits with an error and keeps any successful
verdicts already collected. Failed requests are not cached as completed. Rerunning
the same command reattaches to the original jobs; it does not resubmit failed
requests. To retry them, copy the verdicts file, if it exists, to a new path and
rerun with that `--verdicts` path. Do not copy the batch sidecars. Keep the same
corpus and model configuration so the copied verdicts remain valid. Only requests
without cached verdicts enter the new job and its budget estimate.

## Links

[API reference](https://themains.github.io/piedomains/) |
[Examples](https://github.com/themains/piedomains/tree/main/examples) |
[Changelog](https://github.com/themains/piedomains/blob/main/CHANGELOG.md) |
[Sandbox guide](https://github.com/themains/piedomains/tree/main/examples/sandbox)

## Development

```bash
git clone https://github.com/themains/piedomains
cd piedomains
uv sync --all-groups
uv run pytest tests/ -v
```

## License

MIT

## Citation

```bibtex
@software{piedomains,
  title={piedomains: classify website content from homepage text},
  author={Chintalapati, Rajashekar and Sood, Gaurav},
  year={2026},
  url={https://github.com/themains/piedomains}
}
```
