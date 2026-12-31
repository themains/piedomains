# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.21.0] - 2026-12-31

### Added
- Add `score_government` for extracted text and `score_government_html` for HTML bytes.
  The US and international models score saved pages offline. A flag calls for
  review. The existing 44 topic predictions are unchanged.

## [0.20.0] - 2026-12-23

### Added
- **Words from the page's link paths join the model text**, after the title and
  description: the 50 most frequent words in its `<a href>` paths
  (`/casino/slots/bonus` gives `casino slots bonus`), following Homepage2Vec. Only
  paths are read, not the linked sites' names. Chosen on half the UT1 evaluation
  set, then confirmed on 1,024 held-out UT1 x Tranco domains never used before:
  correct labels 682 to 696 (+25 / -11 as shipped, McNemar p=0.029), `adult` recall
  149 to 151 of 200, one new `adult` false positive; no class lower. The model was
  not retrained, and a retrain builds its text the same way.
  - Only http(s) and relative links count, in any letter case; not links inside a
    consent notice the fetcher dismissed, nor ones a browser reads as another site
    (`///other.example/x`, `http:other.example/x`).
  - No thin-page floor counts them (live fetch, archive and Common Crawl captures,
    the classifier, training), so a page of links with no text is still thin
    everywhere; training's parked and unavailable checks, which gate on length,
    don't count them either. `TextProcessor.page_texts` returns the model text and
    the countable text together.
  - The LLM classifier's input is unchanged: link words were measured for the text
    model only.
  - Meta keywords were measured the same way and left out: no gain on either set.

### Changed
- **A slow Common Crawl lookup skips that domain instead of stopping Common Crawl
  for an hour.** The pause now follows `commoncrawl_max_timeouts` (new setting,
  default 3) lookups in a row that time out; an answer resets the count, an
  unexplained error does not. In the 0.19.0 evaluation, single timeouts kept
  Common Crawl paused for most of the run, and it recovered no page. A URL on a
  port the index cannot be asked about is settled without a lookup and leaves the
  count alone.
- **Every Common Crawl pause is a setting.** `commoncrawl_timeout_pause` (3600 s)
  and `commoncrawl_block_pause` (86400 s, the FAQ's "wait 24 hours" for a blocked
  address; 0 ignores refusals) join `commoncrawl_max_timeouts`. A refusal is now
  recorded on disk as the time it happened (the lookup process's own time, not when
  it was handled), so a changed setting applies to it. It lives in
  `~/.cache/piedomains/commoncrawl-refused-at`, written under a file lock (waited
  on for at most a second) so two processes recording at once keep the later one; 0.19.0's
  `commoncrawl-paused-until` is no longer read.

### Fixed
- **Log lines that name a page give its scheme, host and path, not its query**,
  which can hold a session or reset token. The URL is split by the standard library
  (`urls.for_log`) where it is logged, rather than searched for in the finished
  line. Common Crawl's errors give the error type and HTTP status rather than
  requests' message, which held the index URL. Since 0.19.0 a query reached the log
  through Common Crawl's 403 and thin-capture warnings. Not yet covered: a URL inside
  the text of an exception from the browser or archive.org libraries.

## [0.19.0] - 2026-12-22

### Added
- **Common Crawl as the last fallback.** A page the live fetch cannot get (bot wall,
  timeout, DNS, TLS, HTTP or connection error), and that archive.org does not have,
  is read from the newest of the last three Common Crawl crawls holding that page,
  through `cdx-toolkit`. Rows report `source="commoncrawl"`; text only. Pages
  robots.txt keeps us from are sent too, since Common Crawl's crawler obeyed robots.txt
  to take them. On 1,558 evaluation domains: 531 captured; 0.770 accuracy on Common
  Crawl's copy vs 0.777 live where both labeled (443); 0.816 on the 49 only Common
  Crawl could read. Follows Common Crawl's published guidance: one domain at a time;
  each lookup in its own process, killed after `commoncrawl_timeout` (120 s), then
  paused for an hour; a 403 pauses it for 24 hours across processes. A domain Common
  Crawl could not answer for keeps its live verdict instead of `cannot_classify`. Settings: `commoncrawl_fallback`,
  `commoncrawl_crawls`, `commoncrawl_timeout`. Not used when `proxy_server` is set,
  since `cdx-toolkit` cannot be pointed at a proxy.
  A Common Crawl page is served from the cache without a screenshot; other text-only
  pages are still refetched so their screenshot can be retried.

### Removed
- `piedomains.fetch.commoncrawl`'s lookup API, shipped since 0.17 but never wired into
  the pipeline: `CommonCrawlRecord`, `crawls_for`, `fetch_record`, `find_record`, and
  `fetch_page`'s `near`, `crawl` and `timeout` arguments. Use `CommonCrawlFetcher`;
  `fetch_page(url, crawls=3)` now returns `None` on a miss instead of a tuple of Nones.
- With `archive_fallback=False` alone, a bot-walled domain no longer always reports
  `bot_blocked`: Common Crawl may recover it. Set `commoncrawl_fallback=False` too.

### Fixed
- **The archive.org fallback no longer loses every domain that meets a refusal.**
  archive.org refuses connections for about a minute at a time. A batch gave each
  domain about 11 seconds of retries and moved on, so the whole stretch failed: in a
  1,570-domain evaluation run, 221 of the 403 domains without a label never reached
  archive.org. A batch now pauses (60 seconds, doubling) and asks about the same domain
  again, and stops only after `archive_unavailable_wait` seconds (600) with no answer.
  On 59 of those domains, refusals fell from 27 to 1 and recovered pages rose from 15
  to 25.
- The wait counts the time spent asking as well as the pauses, and the last pause is
  cut to what is left, so a batch waits the whole budget. The pauses apply to batches
  (more than `batch_size` domains, 10 by default), restarting for each chunk.
- Archive searches are paced at 24 a minute (`archive_search_rate=0.4`), down from 60:
  the `wayback` library's default since it matched archive.org's hard limits.

## [0.18.1] - 2026-12-20

### Fixed
- **robots.txt is obeyed when it or the page redirects** (#192). A redirected
  robots.txt was read as "no file", which allows everything. It is now followed for up
  to two hops, each checked by the address guard before it is requested. On 1,194
  evaluation domains every robots file was reached within two; all 6 longer chains
  ended at a homepage or ad network, so a longer chain is logged and read as no file.
- A page the browser is redirected to is checked against the robots.txt and the address
  guard of where it landed: after navigation, where its HTML is read, and after the
  last read. A refused page is dropped, its screenshot included.
- facebook.fr, instagram.com, tajneflirtuje.com and wunderland.com, whose robots.txt
  disallows `/` behind such redirects, were classified in 0.18.0 and are now
  `robots_blocked`. `configure(obey_robots=False)` still switches robots.txt off.
- A robots.txt over 500 KiB is read to that limit, as RFC 9309 says, instead of
  blocking the site.
- A robots.txt that redirects to a host that then fails disallows. An unreachable site
  still fails open, so a domain that does not resolve reports `dns_error`.

## [0.18.0] - 2026-12-19

### Added
- Cookie and consent pop-ups are answered before a live page is read. The fetcher runs
  DuckDuckGo's autoconsent (vendored at 19.4.0; refresh with
  `scripts/update_autoconsent.py`), set to reject. It knows 2,094 consent managers and
  finds unrecognized pop-ups by their wording and buttons; with no reject button it
  presses "Got it", and only failing that, accept. On 86 European sites it answered
  pop-ups on 23 across 20 consent managers, and cleared the consent walls of lemonde.fr
  and bol.de, at no added fetch time. Screenshots are visibly cleaner. A gain in text
  labels is not shown: labels changed on 9-11 of the 86 sites, against 6 between two
  identical runs. Switch off with `configure(dismiss_consent=False)` or
  `PIEDOMAINS_DISMISS_CONSENT=false`.
- Notices autoconsent cannot answer, such as a bar with only a close icon, are marked
  when drawn fixed over the page and worded as a notice (cookie, privacy, consent, ...),
  unless mostly links or more than half the page. The screenshot hides them and text
  extraction drops them. On homepages of headline lists trafilatura took such a notice
  as the content: six Hearst papers reduced to one 52-word notice and got five different
  labels. Overlay removal leaves HTML without the marks, including the training
  corpus and archive.org captures, untouched.

### Changed
- **Predictions change.** The text the model reads now leads with the page's
  `<title>` and meta description (`og:description` when that is missing). trafilatura is built for articles: on a
  page of thumbnails it drops the captions as boilerplate and keeps stray prose, such
  as a hidden login box, lorem ipsum or a cookie notice. On 1,558 cached live pages of
  the UT1 evaluation set (same HTML both ways), correct labels went from 878 to 942
  (56.4% to 60.5%); `adult` recall from 71.8% to 76.1% and precision from 95.1% to
  96.6%. 87 labels became right and 23 wrong, most of the 23 a store read as its
  topic (`rugbystore.co.uk` -> `sports`). The model was trained without titles;
  training builds its text with the same function, so a retrain includes them.
  Title words count toward the thin-page floor (`min_tokens`), in the live fetcher as
  in the classifier, so a page with a title but little body text can now be labeled
  instead of failing `thin_content`: 3 of 150 cached pages in the release comparison,
  1 of them labeled right. Title and description are read from the document head
  only, never from an SVG `<title>`.
- The UT1 evaluation set drops 12 `adult` rows whose sites no longer are adult: a
  Ukrainian state pharmacy agency, a phone-accessory store, a newspaper, two AI tools,
  parked and expired domains and others. All 200 `adult` rows were reviewed by one
  rule, whatever the model predicted; each removal is recorded in
  `tests/eval/ut1_reviewed.csv` with what the site was on 2026-12-19, and the builder
  takes the file as `--reviewed`. Other classes are not yet reviewed.
- `lxml` is a direct dependency (it already came with trafilatura).
- PyPI metadata describes the package by its task.
- Internal: the Kaggle training scripts share one setup module instead of copying it.

## [0.17.1] - 2026-12-12

### Fixed
- A missing browser is named. Each live page that needed it fails with a new code,
  `browser_missing`, and the command that installs it; the code was `unknown`. This
  happens after an upgrade that brings a new Playwright, which needs its own Chromium
  build. An archived page still keeps its text and lacks only its screenshot.
- When Chromium fails to start, only the pages that needed it fail.
  Cached pages and refused inputs in the same batch used to fail along with them.

## [0.17.0] - 2026-12-12

### Fixed
- An HTTP error page is a failed fetch. A 404, 500 or 503 page long enough to pass
  the content checks was classified as if it were the site, and archive.org was never
  tried. 401, 403, 429 and 503 are `bot_blocked`; every other 4xx and 5xx is
  `http_error`. Both go to the archive fallback.
- robots.txt is read to the end. One read could return only the first packet, and rules
  parsed from part of a file can allow a page the rest disallows.
- `max_parallel` is the number of pages a batch loads at once. It limited browser
  contexts only: every page in the batch was opened and loaded together.
- archive.org lookups use `proxy_server` and `user_agent`, and a new `archive_timeout`
  setting (default 60 seconds, as before). Separate lookups now share one rate limit, so
  `archive_search_rate` and `archive_memento_rate` hold across pages.
  `archive_max_age_days=0` means same-day captures only; it used to mean no limit.
- `configure(text_model=...)` and `configure(image_model=...)` win over
  `PIEDOMAINS_TEXT_MODEL` and `PIEDOMAINS_IMAGE_MODEL`, which are read once, with the
  other settings.
- `ImageClassifier` finds screenshots under a relative `cache_dir`, and both classifiers
  read the dated capture when given an `archive_date`, and the right file for a page
  other than the site root.
- Arguments that used to run and return plausible rows now raise: a single string where a
  list of domains belongs (`TypeError`), and `batch_size` or `max_parallel` below 1, an
  `archive_date` not in `YYYYMMDD` form, or a collection with no `domains` list
  (`ValueError`).
- An input that names no http or https page on a valid host (`https://a..example`,
  `ftp://files.example/a`) is `invalid_domain` before anything is fetched. Such an input
  used to be rewritten into a URL on some other host (`https://ftp//files.example/a`).
- LLM image and multimodal answers are used. Every reply was discarded and reported as
  the category `unknown`. A provider failure, or a reply that cannot be read, is
  `llm_error` with no category; it was `unknown`, counted as classified. Image mode finds
  screenshots by the collection's relative paths, and never asks on a domain name alone.
- `classify_by_llm` returns one row per input, in input order, with the same fields as
  `classify()`. A page that could not be fetched is a failed row with the reason, as is
  a page without the text or screenshot the mode needs; both were left out. Multimodal
  mode uses whichever of the two it has.
- `custom_instructions` reaches the model. `classify_by_llm` and
  `classify_by_llm_multimodal` accepted it and ignored it. It can say how to choose but
  cannot add a category.
- An LLM answer outside the configured `categories` is `llm_error` with no category; it
  was returned as if it were one of them. Case is ignored, and the label comes back as
  configured. A prose reply counts only as the label alone or a "Category: ..." line,
  not where it mentions one. `categories` must be a list of non-empty strings.
- A model that cannot be loaded gives each fetched page a `model_load_error` row, and
  failed fetches keep their own reason; `classify()` raised and returned nothing. Calling
  `TextClassifier` or `ImageClassifier` directly still raises, now a `ModelLoadError`.
  A model that fails on one page is `model_error`. Both codes were documented and never
  used.
- `configure(...)` applies every setting it is given or, if one is invalid, none. A
  viewport without a positive width and height, a pattern that does not compile and an
  infinite timeout are refused. `network_quiet_ms=0` skips the wait for a quiet network;
  it waited without limit.
- A host name may start with an underscore (`_svc.example`), and each archive date of
  such a page has its own cache entry.
- A JSON response with an error status is judged by the status (`http_error` or
  `bot_blocked`) and tried on archive.org; it was `content_type_rejected`.
- The capture used for an archive date is the nearest by calendar day, then by time. A
  capture from late the day before could win over one from the day itself.
- `archive_window_days` covers the whole last day; with 0 only a capture at midnight
  could be found.
- `TextClassifier.classify` and `ImageClassifier.classify` refuse a bare string and a
  malformed `archive_date`, and report a URL's host as its `domain`. The text model was
  given the whole URL where it was trained on the host name.
- An `allow_hosts` entry that is not a host name is refused. One made every page
  `private_address`.
- A cache entry is used only if its record is complete and both its files are from the
  fetch on record. Two refreshes of one page at once could leave one's text with the
  other's screenshot. Saving takes a lock file, `.lock`, in the cache directory. When two
  callers using the cache both fetch the same new page at once, both get the first
  complete copy saved. The cache still holds one copy of a page: refreshing it replaces
  the files an earlier result points to.
- The README gives the right Python floor (3.13) and all 22 error codes.
- The http and https requests a live page makes itself (images, scripts, frames) go
  through the address check too. Only the page URL was checked, so a public page could
  make the browser request the cloud metadata address `169.254.169.254` or an intranet
  host. Redirects, WebSockets and popups are not covered; `proxy_server` is the control
  for those.
- A URL's user name and password are redacted (`https://***@host/`) everywhere in a log
  line, and from the CLI's summary on stderr. Result rows keep each input as given. On
  fallback, such a URL, or one on an `allow_hosts` host, is not sent to archive.org.
- An archived page over `max_page_bytes` is `content_too_large`, as a live one is; it
  was parsed whatever its size.
- A URL is requested once, by the browser. A separate HEAD (or ranged GET) went
  first, outside the configured proxy, and blocked other fetches while it waited. What
  the page is now comes from the browser's own response: a type other than HTML, XML or
  plain text is `content_type_rejected`, as is a forced download (which the browser
  already refused to save; it was `unknown`), and a `Content-Length` over
  `max_page_bytes` (5 MB) is `content_too_large`, as is a loaded page that turns out larger
  (a missing or false `Content-Length` no longer gets past the limit). Before, a JSON or image URL was
  fetched and classified. A URL whose path names a download (`setup.exe`) is
  `content_type_rejected` too; it was `invalid_domain`.
- robots.txt is requested through `proxy_server` when one is set, like the page.
- A host name that does not resolve is tried on archive.org, like other failures the
  archive can answer. The address check returned `dns_error` before the fallback ran,
  on both the single and the batch path.
- A screenshot that fails (a web font timing out) no longer fails the fetch. The text
  that loaded is kept and classified; image classification reports
  `missing_screenshot` for that page.
- `classify_from_collection` reads a collection's files from the directory it was
  collected into. The README's collect-then-classify example found no files,
  because `DataCollector` saved to `data/` and the classifier looked in `cache/`.
- `PIEDOMAINS_ALLOW_HOSTS` crashed `Config()` when set; it now takes a comma-separated
  list.
- `PIEDOMAINS_LOG_LEVEL` sets the console log level. It was mapped to a setting
  nothing read.
- Archive fetches use `archive_max_parallel` (default 2). The collector passed the live
  `max_parallel` (default 4) to every fetcher.

- Taking a screenshot no longer changes the page whose text is then read. Playwright
  hid the text caret by leaving `style=""` on every input, textarea and editable
  element, so CSS keyed on that attribute could hide the text (a regression in 0.16.0,
  which moved the screenshot before the text read).
- archive.org exhausting its retries (`WaybackRetryError`) is a retryable
  `connection_error`, not `no_archive_snapshot`. A live timeout whose archive lookup
  also timed out became a permanent `cannot_classify`; it stays a retryable `timeout`.
  Other unexpected archive errors report `unknown` rather than claiming no capture.
- An archived capture of a bot-challenge page is not classified as the site; it reports
  `no_archive_snapshot`. Replaying a collection saved by 0.16.0 still reads the files it
  names, challenge pages included; collect again to replace them.
- archive.org answering 5xx is a retryable `connection_error`, from both the capture
  search and playback.
- Error codes ignore URLs and request paths in the message: a DNS failure for a URL
  ending in `/certificate_verify_failed` was reported as a permanent `tls_error`. An
  HTTP status is read from the exception's response, or from its number
  (`status 503`), not from a URL in the message, and Chromium's `net::ERR_*` code
  wins over anything in the failing URL.
- Python `ssl` errors for a protocol or cipher mismatch (`NO_SHARED_CIPHER`,
  `TLSV1_ALERT_PROTOCOL_VERSION`, `UNSUPPORTED_PROTOCOL`) are `tls_error`, not a
  retryable `connection_error`, matching Chromium's equivalent.
- Every result row has every documented key, on every path. Fetch failures and
  screenshot results lacked `text_path`, `reason`, `raw_predictions` and others, so
  reading them raised `KeyError`. Rows also carry `source` and `snapshot_timestamp`.
- One row per input, in input order. A repeated input gets its own row; before, `[a, a,
  b]` came back as `[a, b, a]`.
- A cache hit keeps where and when the content was fetched. It reported archived
  content as live and stamped the time of the cache read. Each cache entry now saves a
  record of its fetch under `pages/`; entries cached by earlier versions have none and
  are fetched again.
- A refresh that returns less than the cached copy (a screenshot but no HTML) no longer
  leaves the old HTML to be served by the next cache hit.
- Timestamps parse as ISO 8601. They ended in `+00:00Z`, which `datetime.fromisoformat`
  rejects.
- A text-model error is recorded on its row. The row said `failed` with `error=None`
  and was not counted as failed. A screenshot-model error on one page fails that row
  instead of switching the screenshot model off for the whole run.
- `classify_domains(method="combined")` and the CLI's `--method combined` use
  screenshots. They called the text-only path.
- Each input's row now comes from that input's own fetch. Rows, collection entries
  and screenshots were matched by URL or domain, so two spellings of one page
  (`a.com`, `https://a.com`), a repeated input, or two pages of one site could get each
  other's answer, error code or screenshot. They are paired by position now, and a
  classifier or collection that drops an input raises instead of being papered over.
- A page named more than once in one call is fetched once, on every path; before,
  the single-page path fetched each occurrence and the batch path fetched once per
  chunk of 10.
- Pages that differ by scheme, trailing slash or fragment route (`http://` and
  `https://`, `/catalog` and `/catalog/`, `/#/news` and `/#/shop`) are separate pages,
  in the cache and in a call; spellings of the site root are one page.
  `paper.example?lang=en` parses to the domain `paper.example`, `HTTPS://a.com` is a
  URL rather than a host named `HTTPS:`, and an unparseable input fails on its own
  instead of aborting the call.
- `PlaywrightFetcher.fetch_batch` returns results in input order, as documented, and
  writes each input's screenshot to that input's path.
- `classify_from_collection` returns one complete, annotated row per collected input,
  like `classify()`; its `output_file` holds the rows and a run report. The report's
  `missing` lists inputs as given, so two pages of one site are told apart.
- A cache write that fails (a read-only file, a full disk) fails that page instead of
  ending the run; if only the fetch record cannot be written, the page succeeds and is
  fetched again next time. A corrupt or incomplete record is a cache miss, not a crash.
- Two pages of one site are fetched, cached and classified separately. The cache was
  keyed by domain, so `example.com/news` and `example.com/shop` shared one set of files
  and one prediction. A page other than the site root is now keyed by its path and
  query too. `fetch_batch` takes the screenshot path for each URL from the caller
  instead of naming files itself.
- Console logs go to stderr. On stdout they came before the CLI's results, so
  `--output json` did not parse.

### Changed

- `parse_llm_response` takes the allowed categories as a second argument.
- A model's version is a setting: `text_revision` and `image_revision` take a Hugging
  Face commit, tag or branch (`"main"` for the newest). Empty, the default, is the commit
  this release was tested with. They replace the `latest` argument, which loaded that
  commit either way and is gone from every method. `use_screenshots`,
  which came after it in `classify()`, must now be passed by name.
  `resolve_text_model` and `resolve_image_model` return the source and its revision.
- New direct dependencies: `filelock>=3.20`, `idna>=3.10` and
  `pydantic-settings>=2.14.1`. All were already installed by others.
- Modules are grouped by pipeline stage, so imports change.
  `piedomains.fetchers` is now `piedomains.fetch`, split into `base`, `live` and
  `archive`, with `commoncrawl`, `netsafety`, `politeness`, `blocking` and
  `content_checks` (was `content_validation`) beside them. `data_collector` is
  `collection`. `text_processor` and `images` are `extract.text` and
  `extract.screenshot`. `text`, `image`, `fusion`, `labels`, `checkpoints` and
  `constants` are under `classify`, with `taxonomy` (was `training.taxonomy`), so
  classifying no longer imports the training scripts. `llm_classifier` is
  `llm.classifier`, and `piedomains_logging` is `logs`. The top-level names
  (`DomainClassifier`, `classify_domains`, `DataCollector`, ...) are unchanged.

- Settings are typed fields (pydantic-settings) instead of a dict. Read them as
  attributes, `get_config().archive_fallback`; `Config.get`, `set` and `update` are
  gone, and `Config` takes keyword arguments. A misspelled setting name or an invalid
  value (`http_timeout="soon"`, `multilabel_threshold=1.5`) raises instead of being
  stored; an invalid value in the environment raises too, where it was logged and
  replaced by the default. A misspelled or retired `PIEDOMAINS_` variable is still
  ignored. Every setting can be set as `PIEDOMAINS_<NAME>`. `text_max_length`, `text_model` and `image_model`
  were read but had no default; they now do.
- `DataCollector` caches to `cache/` by default, like `DomainClassifier`, instead of
  `data/`. A collection records that directory as an absolute path, and
  `load_collection` returns absolute file paths.
- `fetch_batch(urls, screenshot_paths)` needs a path per URL; it took a `cache_dir`.
- `classify_from_collection(..., output_file=...)` writes `results` and `report` for
  every method. The text format's `inference_timestamp`, `model_used`, `total_domains`,
  `successful` and `failed` are gone from the top level.

### Removed

- The `content_safety_mode` setting (`PIEDOMAINS_CONTENT_SAFETY_MODE`) and
  `content_length_limits`, replaced by `max_page_bytes`. `ContentValidator`,
  `ContentValidationResult` and the sandbox suggestions, replaced by `url_refusal` and
  `response_refusal` in `fetch.content_checks`.
- Settings that had no effect on fetching or classification, or whose only reader is
  gone: `batch_size`, `block_media`, `html_extension`, `image_extension`, `image_size`,
  `log_format`, `log_level`, `max_content_length`, `max_retries`, `model_cache_dir`,
  `parallel_workers`, `retry_delay`, `sandbox_mode_required`, `webdriver_timeout` and
  `webdriver_window_size`. `configure()` raises on them. `PIEDOMAINS_LOG_LEVEL` and
  `PIEDOMAINS_LOG_FORMAT` still work; the logger reads them itself.
- Methods and functions nothing in the package called: `PlaywrightFetcher.fetch_html`,
  `fetch_content` and `fetch_screenshot`, `ArchiveFetcher.fetch_html` (use
  `fetch_single`), `AddressGuard.allows_url` (use `check_host`), `Config.to_dict` (use
  `model_dump`), `get_valid_categories`, `is_valid_category` and `get_category_count`
  (use `classify.constants.classes`), and the logging helpers `clear_context`,
  `set_level`, `get_effective_level`, `disable_logging` and `is_debug_enabled` (use
  `configure_logging` or the standard `logging` module). `LLMConfig(usage_tracking=...)`,
  which nothing read. `get_custom_prompt`: the two prompt functions take
  `custom_instructions`.
- The modules `piedomain` (the legacy engine; only its URL parser was still used),
  `context_managers`, `http_client` and `utils` (with `safe_extract`). Turning an input into a
  URL and a domain now lives in one module, `urls`, instead of five places. Only the
  scheme and host are normalized: a default port is dropped (`https://a.com:443` is
  `a.com`), and an international host is reported and cached in punycode
  (`xn--bcher-kva.de`). The path, query and fragment are fetched exactly as typed.
- An input that names no valid host (`./foo/bar`) gets a hashed cache name; it could
  name a path inside the cache directory. `allow_hosts` entries match however they are
  spelled (`Bücher.de` matches the punycode host). A row's `domain` never includes a
  user name or password from the URL.
- `ContentProcessor`, a second content cache keyed by domain. The text and image
  classifiers built one and never used it.
- Combined classification answers pages that have a screenshot but no usable text, with
  the screenshot model's prediction. The fusion step checked the screenshot model's 39
  classes against the full 44-class order and refused, so these pages got no answer: 28
  of 479 fetched pages in a UT1 run. The screenshot model agrees with UT1 on 9 of those
  28, often at low confidence (median under 0.15).

## [0.16.0] - 2026-12-10

### Breaking

- Requires Python 3.13 or newer. Runtime dependency minimums rise to releases that
  install there: numpy 2.1, Pillow 10.4, aiohttp 3.14.2, torchvision 0.21, playwright
  1.48, litellm 1.106, requests 2.32.2 and warcio 1.8.2. huggingface-hub is capped
  below 3.
- New error code `tls_error` for TLS faults in the site's own setup: an expired,
  self-signed or wrong-host certificate, or no protocol or cipher in common. It is not
  retryable; the archive.org fallback tries these domains. Certificate failures
  reported by requests were `connection_error` (retryable) before, so callers that retry
  on `retryable` stop retrying them; Chromium's were `unknown`. The R sibling, rdomains,
  needs the same contract update.
- Removed the `validate_domain_extensions` setting, which never took effect.
- Removed `safe_extract`'s `numeric_owner` argument. Extraction now uses the `tarfile`
  data filter, which drops archive ownership and normalizes permissions (a `0444` file
  extracts as `0644`).

### Security

- `safe_extract` no longer lets archive members escape the target folder through a
  sibling folder sharing its name prefix or through hard links. It now checks members
  with the standard library's `tarfile` data filter (PEP 706).
- The browser refuses file downloads and blocks service workers. Both were on by
  Playwright default, and service-worker requests skipped the resource blocking.

### Fixed

- Screenshots show the styled page. They were taken after the text read, which removes
  `<style>` elements, so they showed unstyled pages unlike the training screenshots.
  On 234 pages, image-model agreement with UT1 rose from 119 to 131.
- Fastly bot checks and CloudFront error pages are reported as `bot_blocked` and sent to
  the archive.org fallback instead of being classified as the site.
- Batch fetches no longer fail with "bound to a different event loop" after the first
  batch (13% of domains in a 1,590-domain run).
- Bare domains on TLDs that match blocked extensions (`.app`, `.run`) are no
  longer rejected as downloads.
- Chromium network errors are named (`dns_error`, `connection_error`, `timeout`)
  instead of `unknown`. Batch fetches send timeouts, connection, HTTP and TLS failures
  to archive.org, as single fetches did, and stop at archive.org's first rate-limit
  answer. Fetch results gain `archive_error_code`.
- A page that breaks the in-page text script no longer fails the fetch; text comes from
  the captured HTML. Thin-page results now keep the page title and description.

### Added

- `tests/eval/ut1_tranco.csv`: 1,570 popular domains labeled by the UT1 blacklists,
  kept out of training, and `training/build_ut1_eval.py` to rebuild it.
- Training: `stage_images` command; Kaggle kernels share one bootstrap, and
  `push_kernel.py --print` emits the standalone source to paste.

## [0.15.0] - 2026-10-13

### Added

- Add `--batch` to corpus relabeling using batchlane, with saved request snapshots,
  resumable collection, and an estimated-cost check before submission. Resuming
  reuses the accepted estimate so pricing changes cannot block collection. Completed
  caches and dry runs validate the original documents and configuration. Provider
  failures retain successful results; explicit retries submit only unfinished work.

### Changed

- Require Python 3.12 or newer and refresh locked dependencies.

### Fixed

- Isolate the batch memory test from real content fetching and measure its Python
  allocations independently of process RSS. Close the WARC fixture's record buffer.

## [0.14.0] - 2026-08-17

### Changed

- Moved the default text and image checkpoints to the `gojiberries` Hugging Face
  organization and pinned every runtime and training download to an immutable commit.
  Aligned the fusion sidecar with the current 44-label runtime taxonomy and pinned
  image-unsupported classes to text-only weights.
  Removed the unused 491 MB TensorFlow SavedModels and their obsolete downloader from
  the wheel.
- Removed the bundled per-category pickle calibrators and their scikit-learn runtime
  dependency; calibration metadata now travels with the Hugging Face checkpoints.
- Raised the Transformers floor to 5.0, matching the version that wrote the published
  checkpoints and their tokenizer metadata.
- Replaced Hatchling and Git-derived versions with `uv_build` and an explicit project
  version, matching the py-canon standard.
- Consolidated publishing in `release.yml` and removed the legacy
  `python-publish.yml` workflow.

## [0.13.0] - 2026-08-02

### The crawler identifies itself and obeys robots.txt

The live fetch path never read robots.txt, never delayed between requests to one host, and
sent a user-agent impersonating Chrome on macOS while Chromium launched with
`--disable-blink-features=AutomationControlled`. That flag contradicted this project's own
position, stated in `blocking.py`: *"detection plus an archive.org fallback is the honest
response rather than an evasion arms race."*

- robots.txt honored via `protego`, Scrapy's parser, fetched with `aiohttp` — already a
  declared dependency that was imported nowhere. `ErrorCode.ROBOTS_BLOCKED` has existed
  since the taxonomy was written and was only ever produced by the archive path.
- Per-host throttling and a real concurrency bound. `max_parallel` bounds browser
  *contexts*, not navigations — a page is opened per URL and all are gathered at once, so a
  batch of 500 arrived simultaneously.
- The user-agent identifies the package, carries a contact URL, and takes its version from
  installed metadata.
- Robots failures are directional: a 5xx or unparseable body fails closed, but an
  unreachable host fails **open** so the fetch reports the real `dns_error` rather than
  claiming the host refused us.

Measured on eight live domains: 7 ok, 1 `robots_blocked` (reuters.com, which genuinely
disallows crawlers). etsy.com still hit a DataDome wall and still came back ok, recovered
by the archive fallback.

**Robots decides before any request is made.** The content preflight in
`_validate_url_security` used to run first, so a host whose robots file disallowed `/` was
sent a HEAD — and possibly a ranged GET — and only then reported `robots_blocked`. Asking
permission after taking the thing is not compliance. The order in both `fetch_single` and
`fetch_batch` is now address check, offline URL validation, robots, then preflight, and a
loopback server that records its requests holds it in place.

### An address guard, and honesty about what it cannot cover

Nothing checked where a domain resolved, so one redirecting to `127.0.0.1` or the cloud
metadata endpoint `169.254.169.254` was fetched.

- New `netsafety.py`, stdlib `ipaddress`, resolve-based rather than parse-based so
  `http://2130706433/` cannot walk past it. Every resolved address is checked, not the
  first — the browser resolves independently and may pick a different record.
- **The larger hole was not the browser.** `content_validation.py` was issuing
  `requests.get(allow_redirects=True)` and reading the first kilobyte from wherever a
  hostile host pointed, before Chromium existed. Both it and the robots fetch now use
  `allow_redirects=False`.
- `page.route` cannot veto a server-side 3xx — verified against a local server, where the
  handler saw `/evil` but not `/landing`. New `proxy_server` config routes the browser
  through an egress proxy such as Stripe's Smokescreen, which does cover redirect hops and
  DNS rebinding. The module docstring states what the in-process check cannot do.

### Common Crawl as a third content source

Beside the live fetch and archive.org. Coverage is a sample rather than a census —
CC-MAIN-2026-30 holds cnn.com's `robots.txt` and no homepage — and the index server
returned 502/504 on four of five probes, so every call retries and the live test skips
rather than fails. `warcio` parses the WARC.

Crawls are ranked nearest-first by real calendar distance. Two arithmetic shortcuts were
tried and both misordered: `month * 4` puts 31 December in week 48, and `year * 53 + week`
invents a 53rd week in 52-week years, scoring a January crawl and a December one as equally
close to 31 December when they are 19 and 16 days away. With `max_crawls=3` either error
can push the best capture out of the window.

### Fixed

- `fuse.py` reported "Fusion beats text alone" on a **0.0002** macro-F1 difference produced
  by a fusion whose fitted text weight was 0.987 and which changed no predictions at all.
  It now requires a paired McNemar test and no macro-F1 regression. Under the corrected
  rule fusion does not help: on 1,604 paired domains the best variant changes **zero**
  predictions (p=1.000).
- `fuse.py` then still ranked three fusion variants by **test** macro-F1 before running one
  unadjusted McNemar on the winner — a winner's-curse test with no nominal false-positive
  rate — and could certify the stacker while serializing a weighted blend, publishing a
  combiner that was never the one tested. The challenger is now fixed on the fit split
  before the test split is touched, exactly one paired test runs, and the tensor tested is
  the tensor written to `fusion.json`. The stacker has no inference path, so it is reported
  as a diagnostic and never gated on.
- `parse_batch_response` silently returned only the **first** element of any batch reply.
  `_extract_json` tried a single-object regex before parsing the whole response, and that
  regex matches the first `{...}` inside a JSON array. Dead code until now, so it never bit.
- The batch parser accepted categories outside the supplied vocabulary without comment;
  invented labels are now flagged rather than silently accepted.

### Added

- `training/relabel.py` and `relabel_audit.py`: an auditable LLM re-labelling pass, with
  caching keyed on a prompt hash, an enforced spend cap, and label quarantine. Its control
  class **failed** at 31.7% disagreement against a 15% bar, so `data/prepared-relabelled/`
  must not be trained on.


### A domain can now carry more than one label

The categories were never mutually exclusive and could not be made so while they were one
flat list. Four different questions share the vocabulary, and sorting the 44 classes by
which one they answer shows the error rate tracking the axis rather than the class:

| axis | classes | held-out docs | error |
|---|---|---|---|
| status — `parked`, `unavailable` | 2 | 378 | **1%** |
| topic — `automobile`, `sports`, `religion` … | 24 | 2,680 | 15% |
| risk — `adult`, `gamble`, `drugs` … | 5 | 429 | 21% |
| form — `shopping`, `news`, `forum` … | 13 | 1,177 | **31%** |

`shopping` says what a site *does*; `automobile` says what it is *about*. A car dealership
is honestly both, so the argmax had to throw one away — and about a quarter of all errors
came from exactly that. `cnn.com` is the clean case: `news` 0.63 and `radiotv` 0.28, and
the `news`↔`radiotv` pair cost 20 errors on its own.

Every result row now carries `categories`, a list of every label above
`multilabel_threshold` (default 0.10), highest first. `category` is unchanged — still the
argmax — so nothing breaks.

| | chance the right label is reported | labels per domain |
|---|---|---|
| argmax alone | 79.7% | 1.00 |
| **p ≥ 0.10** | **86.6%** | **1.35** |
| p ≥ 0.05 | 90.1% | 1.86 |

65% of domains still get exactly one label. No retraining was involved: the model already
computed the distribution and the argmax discarded it.

**That is a recall number and must be read as one.** Reporting more labels trivially raises
the chance of covering the gold one, and the evaluation gold is single-label — so it cannot
say whether a second label is *correct*, only whether the right one is present. When a
domain labeled `automobile` also gets `shopping`, this data cannot tell a car dealership
from noise. Settling that needs a gold set annotated with every applicable label, which
does not exist yet.

This is the same conclusion IAB and Cloudflare reached: IAB ships arrays of categories,
Cloudflare multi-labels with a cap of two. A faceted redesign — separate heads per axis —
was designed in `docs/taxonomy.md` and declined in favor of this, which buys most of the
benefit without changing the label space or the return shape.

### Changed

- **Category names are flat.** `hobby/cooking` → `cooking`, `recreation/sports` → `sports`,
  and seven more. `hobby/` and `recreation/` were Shallalist's filing structure, not part of
  the answer, and the children are unique across the label space so nothing is lost. Still
  44 classes. Raw Shallalist inputs keep their prefixes; only the emitted label is flat.

### Fixed

- `constants.get_category_count`'s doctest claimed 47 categories and had done since the list
  became 44. It only runs in the full suite, which is how it survived.
- **`redirector`'s exclusion was justified with a false reason.** The docstring said such a
  page "has no content by construction" — that reads the name as an HTTP 301. Shallalist
  means proxy and circumvention sites: `hotspotshield.com`, `hidemyass.com`,
  `anonymizer.com`, with Curlie filing 13 of the 14 Tranco-ranked ones under `Computers`.
  Those have plenty of content. The real reason is a **labeling** failure rather than a
  taxonomy one: sampling 400 from the corpus gives 46% thin, 19% parked, 7% bot-walled and
  27% usable — and six of twelve sampled usable pages were not proxies at all, but a Chinese
  glassware manufacturer, Japanese adult manga, an empty WordPress install and an article on
  internet exchange points. Cheap TLDs get recycled and the 2015-era list no longer
  describes the 2022 page.
- `anonvpn` is recorded as what it is: not a category but a list of network endpoints. Of
  7,001 entries, 94% are bare IP addresses and 4% residential reverse-DNS; **exactly one has
  a fetched page.** This is a domain classifier — there is no homepage at `67.164.45.55`.

## [0.12.0] - 2026-07-31

The model was reading an alphabetised set of words.

`TextProcessor.clean_and_normalize_text` deduplicated tokens twice, sorted them
alphabetically and stripped every non-ASCII character. The stored training text was
literally `"accueil adresse alfonso aller anciens animation ans archives..."`. Across 14
real pages that discarded **73% of all words**; `asahi.com` kept 2.7% of its own.

Three things were lost, and each mattered more than it sounds:

- **Term frequency.** 200 mentions of sport and one sportsbook advert in the footer
  weighed the same. That is the mechanism behind `deadspin.com` being classified `gamble`
  at 0.98 confidence.
- **Word order**, to an alphabetical sort — which nullifies the reason to use a contextual
  encoder at all.
- **Every non-Latin script**, making a multilingual model multilingual in name only.

None of it was unreasonable for the model it was built for: a `GlobalAveragePooling1D`
bag-of-embeddings is order-invariant by construction. It simply was not revisited when the
model became mmBERT.

### `parked` is a category now, and it is the best class in the model

Restoring term frequency exposed something the old cleaner had been hiding: **7.9% of the
training corpus is domain-parking placeholders**, and they concentrate hard.

| class | was parking pages |
|---|---|
| **drugs** | **42%** |
| webmail | 23% |
| downloads | 18% |
| adult | 17% |

Expired pharmacy domains get parked, so the model had learned that a "this domain is for
sale" template *means* drugs — the complete explanation for `zappos.com`, `newlook.com` and
`suicidepreventionlifeline.org` all returning `drugs` at low confidence on an independent
test set. Exact-text deduplication missed all of it, because the pages differ only by the
domain name embedded in them.

`parked` now scores **F1 0.992** on 378 held-out documents. Contamination is 0.0% in every
class it was taken from. `ringtones` falls below the 100-document floor as a result — it
was largely parked domains — so the label set is 47: the previous set minus `ringtones`,
plus `parked`.

### Measured

| benchmark | v0.11 | v0.12 |
|---|---|---|
| **Curlie x Tranco agreement** (155 domains, independent human labels) | 0.529 | **0.543** |
| hand-labelled eval, defensible alternates credited (49) | 0.735 | 0.714 |
| calibration ECE | 0.149 | **0.010** |
| blockable-category rate on Tranco-top-100k | 13% | **9%** |

The differences on the small sets are inside noise (SE ≈ 0.04 and ≈ 0.065). The Curlie
figure is the one to weigh: independent labels, larger sample, and it shares neither the
taxonomy nor the selection bias of the training corpus.

On the five live pages that motivated this work, fetched today and each scored through the
pipeline its own release actually shipped:

| domain | v0.11 | v0.12 | |
|---|---|---|---|
| cnn.com | movies 0.32 | **news 0.63** | fixed |
| formula1.com | gamble 0.65 | **automobile 0.38** | fixed |
| newlook.com | drugs 0.36 | **shopping 0.32** | fixed |
| zappos.com | drugs 0.48 | adult 0.22 | still wrong |
| deadspin.com | gamble 0.99 | gamble 0.62 | still wrong |

Three of five, not five of five. `deadspin.com` today is sports reporting with one
metaphorical "gambled" in a headline, and it is still called `gamble` — less confidently,
which is the calibration working, but the label is wrong. `zappos.com` moved off `drugs`,
which was the parking-page artifact, onto `adult`, which is the model reading a page of
women's shoe listings. Both are genuine remaining errors and neither is claimed as fixed.

### Two things that looked obviously right and were not

**Stripping standalone punctuation.** Table pipes and layout dashes are 4.8% of tokens and
40% of the 99th-percentile page, so removing them seemed clearly correct. Trained both ways
on otherwise identical corpora it was *worse*: Curlie 0.543 → 0.523 and held-out macro-F1
0.7267 → 0.7134. Structural punctuation evidently says something about what kind of page it
is. Available as `strip_punctuation=True`.

**trafilatura as the extractor.** It cuts `deadspin.com`'s gambling tokens from 260 (7.1%
of the page) to 7 (1.1%), which matters far more now that frequency is preserved — under
the old deduplicating cleaner both collapsed to one. It is the default, and an earlier note
in this repo claiming it was worse was measured wrong: it compared trafilatura's raw words
against the legacy cleaner's *cleaned* tokens.

### The ensemble was built, measured, and not shipped

Combining the two models was tried four ways, all scored on the same 1,725 paired domains
with both checkpoints verified disjoint from that split:

| combiner | out-of-fold CV | test macro-F1 | vs text |
|---|---|---|---|
| **text only** | — | **0.7067** | — |
| image only | — | 0.3306 | −0.376 |
| stacked, logistic | 0.6534 | 0.6749 | −0.032 |
| stacked, gradient-boosted | 0.6363 | 0.6550 | −0.052 |
| stacked, MLP | 0.6488 | 0.6632 | −0.044 |

Every combiner is **worse** than text alone, and the nonlinear ones are worse than the
linear one — 1,770 fitting examples across 47 classes is ~38 each, and the extra capacity
buys overfitting. Weighted per-class fusion independently reached the same conclusion by
driving the text weight to 1.0, which is the fitted way of saying "ignore the screenshot".

So `classify()` stays text-only and the screenshot model stays opt-in. A 224px screenshot
carries little that the page text does not, and at 0.331 macro-F1 it is too weak for a
combiner to recover anything from.

### The screenshot model was retrained anyway, and it is better

It stays because callers with no text — bot walls, image-only landing pages, JS-heavy
sites — are a real case, and for them a weak answer beats no answer. So it was retrained
against splits aligned to the current text corpus. On screenshots captured today, scored
on the 124 domains the new checkpoint provably never trained on:

| | accuracy | macro-F1 |
|---|---|---|
| previous | 0.290 | 0.214 |
| **retrained** | **0.339** | **0.284** |

At n=124 the standard error on accuracy is about 0.042, so the accuracy gain is inside
noise on its own; both metrics move the same way, which is the reason to prefer the new
one rather than proof it is better. Held-out 2022 captures: 0.456 / 0.370.

The checkpoint carries `train_domains.json` — the list of domains it was fitted on. Split
files were not enough: a checkpoint outlives the splits it was trained against, and two
runs in this cycle were invalidated by exactly that while every split file looked
consistent.

### Added

- `strip_punctuation` and `text_cleaning` config, both defaulting to the measured winner.
  `text_cleaning="legacy"` reproduces v0.11 exactly.
- `piedomains.training.stack` — selects a late-fusion combiner across logistic,
  gradient-boosted and MLP families by out-of-fold macro-F1 on stratified 5-fold CV.
- `piedomains.training.train_joint` — a two-tower model over both representations.
- Anti-bot interstitials are refused at corpus-preparation time rather than trained on.

### Fixed

- **The screenshot-only path failed on pages with no text — the pages it is for.**
  A page below the 30-token floor failed the whole fetch before the screenshot was ever
  taken, so `classify_by_images()` returned nothing for `espn.com`, which renders 11 words
  and a complete homepage. The floor exists so thin text is never cached — that stands —
  but it now drops the *text*, not the page: the screenshot is captured first, HTML and
  text are cleared so nothing thin is written, and the row survives carrying
  `thin_content`. The text path was also silently filtering these rows out of its results
  entirely; it now reports them with the fetcher's own reason instead of dropping a domain
  the caller asked about.
- **Training metrics described weights nobody could load.** `evaluate_split` scored the
  in-memory model, which after early stopping is the *last* epoch, while the artifact on
  disk is the *best*. Both trainers now reload the saved checkpoint and log which epoch
  they are scoring.
- **A checkpoint could be scored on data it trained on.** Re-preparing the text corpus
  reshuffled the split assignments, so 73% of the new test domains were in the old training
  set. The guard compared *split files*, which agreed perfectly because both had been
  rebuilt with `--respect-splits` — it could not see that the checkpoint predated them.
  Checkpoints now record their own training domains and fusion interrogates that.
- `fuse.py` chose between fusion forms by comparing macro-F1 on the **test** split, making
  the reported number optimistically biased. It now chooses on the fit split.

## [0.11.0] - 2026-07-30

Screenshot classification works again, and it is opt-in because the measurement says so.

`classify_by_images()` has raised since 0.8.0, when the old ResNet50 was withdrawn: it
reported 52.9% with `base_model.trainable = False` — only a linear head was ever fitted —
and in production labeled Khan Academy and Yahoo as `porn`, because the serving path
divided pixels by 255 before a graph that already baked in `resnet50.preprocess_input`.
It is replaced by a fully fine-tuned, temperature-calibrated SigLIP2 model.

### The number that matters

**On screenshots taken today the image model scores 0.317 accuracy / 0.212 macro-F1.**
Not the 0.429 it gets on the corpus it was trained from. The training screenshots are 2022
captures and inference runs on pages rendered now; measured on 183 self-captured
screenshots of held-out domains, that four-year shift costs about 0.11 accuracy.

### Fusion was measured and not adopted

Calibrated late fusion, fitted on 1,704 held-out paired domains and scored on 1,742 more:

| model | accuracy | macro-F1 |
|---|---|---|
| text only | 0.794 | 0.699 |
| image only | 0.429 | 0.306 |
| fused (per-class) | 0.798 | 0.700 |

+0.001 macro-F1 is noise at that sample size, and the fitted text weight is **0.973** — the
optimizer puts almost nothing on the screenshot. So `classify()` now returns the text
answer by default and does not load a 350MB vision model to gain nothing.

**Read this before re-deriving a different number.** The first fusion run reported image
only at 0.768 and made fusion look like a clear win. It was wrong. `prepare_text.py` and
`prepare_images.py` each shuffled *their own* list with the same seed, and the lists differ
(46,754 documents against 44,712 screenshots), so a domain landed in unrelated splits on
each side — about 80% of the domains fusion scored on were in the image model's training
set. `prepare_images.py --respect-splits` fixes it; image only fell 0.768 → 0.429.

### Breaking

- **`classify()` is text-only by default.** Pass `use_screenshots=True` to fuse. The CLI's
  `--method` default moves from `combined` to `text` for the same reason.
- `classify()`'s docstring no longer claims to be "the most comprehensive classification
  method ... for maximum accuracy". It was not.

### Added

- **The training scripts ship with the package**, as `piedomains.training`. Every accuracy
  figure here is produced by one of them, and a number nobody can re-run is a number taken
  on faith. `classify_domains --training-scripts` prints where they installed; each runs as
  `python -m piedomains.training.<name>`.
- `piedomains.training.validate_curlie` — scores the model against Curlie's human labels on
  Tranco-ranked domains, an independent set that shares neither the taxonomy nor the
  selection bias of the training corpus.
- `piedomains.training.capture_screenshots` — captures through the same `DataCollector`
  used at inference, so training data matches serving.
- `screenshot_scale` config (default 1), threaded into Playwright's `device_scale_factor`.

### Fixed

- **Archived captures bypassed the thin-content floor.** Archive text is fetched as raw
  HTML rather than rendered, so it never reached the check the live path has had since
  0.7.0. `sapphirecasino.com` was recorded as a successful fetch from a 114-byte capture
  holding four characters of text — a blank document and a blank screenshot, stored as data.
- **Corpus downloads gave up on transient failures.** One 502 from Harvard Dataverse killed
  a two-hour training run. Downloads now retry 429/5xx with backoff and resume a broken
  transfer by range; a tarball that still fails is skipped, named and counted rather than
  aborting the run.
- Browser-context settings are built in one place, so screenshots taken by the batch path
  cannot drift from those taken by the single-domain path.

## [0.10.0] - 2026-07-28

Stops asking the model questions a page cannot answer.

The 39 classes conflated three unrelated questions — what a site is about, whether you
would block it, and how it is built and monetised — into one mutually-exclusive softmax.
`amazon.com` is a shopping site that also runs one of the largest ad networks on the web;
forced to choose, the model picked `adv` and we scored it wrong.

One rule decides every case: **is it visible in the page text?**

Measured on `tests/eval/labels.csv`, 51 scored, same cached content throughout:

| | accuracy | macro-F1 | English acc/F1 | non-English acc/F1 |
|---|---|---|---|---|
| 0.8.0 | 0.627 | 0.602 | 0.643 / 0.642 | 0.556 / 0.472 |
| 0.9.0 | 0.608 | 0.707 | 0.667 / 0.722 | 0.333 / 0.317 |
| **0.10.0** | **0.725** | 0.705 | **0.738 / 0.729** | **0.667 / 0.536** |

10 domains fixed against 0.9.0, 4 regressed. Every fix the change predicted landed:
`amazon`, `etsy` and `walmart` → `shopping` (were `adv`), `paypal` → `finance` (was
`spyware`), `bitly` → `urlshortener` (was `adv`). It also **reversed 0.9.0's non-English
regression** and beat 0.8.0 there — most likely because the removed classes had been
absorbing pages the model could not read, foreign ones included.

Regressed: `coursera.org`→`jobsearch`, `irs.gov`→`finance`, `nature.com`→`news`,
`nih.gov`→`drugs`. Institutions whose subject matter genuinely overlaps another category.

Calibration is the best of the three: **T = 1.812, ECE 0.123 → 0.010**.

### 💥 Breaking — the label set changed

47 classes, not 39. See `training/taxonomy.py` for the mapping and its reasoning.

- **Removed**: `adv`, `tracker`, `spyware`, `redirector`. These describe who runs a site
  and how it is monetised, which a page does not state — a homepage selling handmade
  goods reads identically whether or not the operator also runs trackers. They were 4.1%
  of training data and sat behind a third of evaluation errors. Cloudflare reaches the
  same conclusion from the other side: it runs these off domain age, reputation and DNS
  behavior, never off content. `redirector` is now an outcome, since such a page has no
  content by construction.
- **Split**: `recreation` → `recreation/{sports,travel,humor,restaurants,wellness}` and
  `hobby` → `hobby/{pets,games-online,games-misc,gardening,cooking}`. `recreation` was
  98% travel-or-sports (278,346 of 283,587); no annotator could apply it consistently, so
  neither could a model, and any evaluation measuring it was partly noise.
- **Merged**: `porn` + `sex` + `models` → `adult`, which can be thresholded for recall as
  a single safety signal rather than a three-way choice.
- **Promoted**: `finance/realestate` → `realestate`, as IAB, Cloudflare and WebOrganizer
  all treat it. `sex/education` → `education` rather than inheriting `adult` —
  conflating sexual health with adult content is what makes filters block the resources
  people most need, and Shallalist's own description concedes the category "can be
  misdetected as porn".

No identity categories exist, deliberately. Cloudflare files LGBTQ beside
`Lingerie & Bikini` and `Swimsuits`; filtering systems that treat identity as sexual
content have a documented history of harm.

`prepare_text.py --raw-categories` reproduces the pre-0.10 label set.

## [0.9.0] - 2026-07-28

Stops discarding 40% of every page before the model reads it.

`filter_non_english` kept only words in NLTK's `words` corpus — a Webster's-era
dictionary with no brand names and no inflected forms. Measured across 20 evaluation
pages it discarded **39.8% of tokens on English pages**: `bbc.com` alone lost `america`,
`american`, `accuses` and `acclaimed`; other pages lost `spotify`, `facebook`,
`download`, `email`. Retraining without it doubles the median document from 73 to 148
words and lifts 6,762 more documents over the minimum-token floor.

Measured on `tests/eval/labels.csv` — same 54 domains, same cached content, only the
filter differs:

| | 0.8.0 | 0.9.0 |
|---|---|---|
| **English** (n=42) accuracy / macro-F1 | 0.643 / 0.642 | **0.667 / 0.722** |
| non-English (n=9) accuracy / macro-F1 | 0.556 / 0.472 | 0.333 / 0.317 |
| overall (n=51) | 0.627 / 0.602 | 0.608 / **0.707** |

**The non-English column is a regression, and the reason is worth stating plainly: this
package is not multilingual, and removing the filter revealed that rather than causing
it.** With the filter on, a French or Japanese page was stripped to the few English
tokens it contained — brand names, `news`, `shop` — and that residue happened to match
the English training distribution. The filter was an accidental domain-adaptation step.
Without it the model sees full French and Japanese, which the Shallalist corpus never
taught it. A multilingual encoder does not make a multilingual system if the training
corpus is English; that needs multilingual training data, not a config flag.

Caveat on that column: **n=9, and the difference is two domains.** It is suggestive, not
established. The English figures rest on 42 domains.

Fixed by this change: `bbc.com`→news, `coursera.org`→education, `nature.com`→science,
`imgur.com`→imagehosting, `leboncoin.fr`→shopping. Regressed: `amazon`/`walmart`→adv,
`paypal`→spyware, plus the three non-English cases above. Three of those six regressions
land in `adv`/`spyware` — classes a page never states, and which a following release
removes from the label space entirely.

### Changed

- `filter_non_english` now defaults to `False`. The flag remains, so 0.8.0's numbers stay
  reproducible, and a test pins the default — flipping it back silently would be
  train/serve skew, not merely a quality regression.
- `tests/eval/labels.csv` gains ten non-English domains. The set was entirely English, so
  the multilingual claim was untestable rather than merely untested.

### Fixed

- `train_text.py` saved a checkpoint every epoch while printing "new best" only on
  improvement, so the artifact left on disk was the *last* epoch rather than the best.
  0.8.0 shipped epoch 4 (val 0.6582) over epoch 3 (0.6634); this release ships the best
  epoch, as intended.

## [0.8.0] - 2026-07-27

Measured on `tests/eval/labels.csv` (44 hand-labelled popular domains) against
identical cached content, so this is model-vs-model with acquisition held constant:

| | TensorFlow (0.7.0) | PyTorch (0.8.0) |
|---|---|---|
| accuracy | 0.395 | **0.590** |
| macro-F1 | 0.262 | **0.607** |
| ECE | 0.210 | **0.190** |

13 domains change from wrong to right, 5 the other way. Fixed: `khanacademy.org` and
`mit.edu` → `education`, `google`/`bing` → `searchengines`, `irs.gov`/`usa.gov`/`nih.gov`
→ `government`, `spotify` → `music`, `imdb`/`netflix` → `movies`, `mayoclinic` →
`hospitals`, `tinyurl` → `urlshortener`. Regressed: `cnn`/`bbc` → `radiotv` (news
outlets with video), and `amazon`/`paypal`/`etsy` → `adv`/`spyware` — both are large,
noisy Shallalist categories.

On a held-out split of the training corpus the model scores accuracy **0.734**,
macro-F1 **0.648**. The old model reported 71.3% on that kind of split and delivered
0.395 on the set above; the gap is what an unchecked in-distribution number looks like.
**0.59 is the honest expectation.**

Calibration is the other half. The raw model is badly overconfident; temperature
scaling (T = 3.416, fitted on validation) takes expected calibration error from
**0.203 to 0.022** on the corpus test split.

### 💥 Breaking

- **TensorFlow is removed.** It ships no `cp314` wheels, which held `requires-python`
  below 3.14 — the standard py-canon matrix. `torch` does, so the upper bound is gone
  and CI runs 3.11 + 3.14.
- **Image classification is unavailable** while the screenshot model is retrained.
  `classify_by_images()` raises `NotImplementedError` naming the reason, and
  `classify()` is text-only.

  This changes no labels. The old "combined" path never merged the two probability
  vectors: it returned the *text* label every time and only averaged the confidences —
  a calibrated, unnormalized text score against an uncalibrated image softmax — so the
  image model could not change an answer, only blur the number attached to it. The
  model it removes reported 52.9% with `base_model.trainable = False` (only a linear
  head was ever fitted) and in practice labeled Khan Academy and Yahoo as `porn`.
  Screenshot *collection* is unaffected.
- Result rows no longer carry `text_category` / `image_category` / `image_confidence`,
  which described a contribution that was never made.

### Changed

- **The text model is a fine-tuned [mmBERT](https://github.com/JHU-CLSP/mmBERT)
  encoder**, replacing `Embedding(525473, 64) → GlobalAveragePooling1D → Dense` — 403 MB
  of embedding table that could not use word order, so `free shipping returns` and
  `free returns shipping` were the same input. Multilingual by design: the old pipeline
  strips non-dictionary words and applies NLTK *English* stopwords, so a non-English
  page degraded to noise before reaching the model.
- **Confidence is a probability again.** Temperature-scaled softmax replaces 39 per-class
  `IsotonicRegression` pickles that were applied elementwise and never renormalized — so
  `confidence` was not a probability and `argmax` was not the argmax of any distribution.
  They had also stopped working entirely: every one unpickles under scikit-learn 1.9 and
  then predicts `NaN`, so all 39 were silently discarded at load and reported confidences
  were raw model outputs.
- **Class order is read from the checkpoint**, not a module constant, so retraining
  cannot silently permute every label.
- Model weights load from the Hugging Face Hub via `transformers`, replacing a hardcoded
  Dataverse datafile id that had no checksum verification and made `latest=True` a no-op
  re-download of the same artifact. Override with `PIEDOMAINS_TEXT_MODEL`.

### Fixed

- `training/prepare_text.py` could not consume the corpus at all:
  - **It extracted the tarball.** `shallalist_all.tar.gz` is 18 GB compressed and expands
    past 47 GB, which fills a normal disk. It now streams.
  - **It looked for labels in the archive.** The archive is flat
    (`shallalist_all/<domain>.html`, no category in the path), and the
    `cbuijs/shallalist` mirror the original notebooks read now 404s — Shallalist was
    discontinued in 2022. `Azothyran/ShallalistMirror` still has all 74 category
    directories and is what is read and cached.
- `piedomain.py` drops from 598 to 302 lines; everything removed was TensorFlow plumbing
  with no caller outside the module.

## [0.7.0] - 2026-07-26

> **Versioning note.** Under the py-canon standard the git tag *is* the version
> (`uv-dynamic-versioning`); there are no version strings in source. Tags in this repo
> stopped at `v0.3.2`, while 0.4.0–0.5.0 were published to PyPI by manual
> `workflow_dispatch` off the old static `project.version`, leaving no tags and no GitHub
> Releases behind. That history cannot be recovered, and tagging guessed commits would
> fabricate it, so it is left alone.
>
> **The 0.6.0 entry below was never published.** PyPI went 0.5.0 → 0.7.0; everything
> documented under 0.6.0 ships inside this release. It is kept as a separate entry
> because it is a distinct, breaking API change and folding it in would misrepresent
> when the work happened.

Measured on `tests/eval/labels.csv` (44 domains, `training/evaluate.py --method text`),
against the same model and the same labels — this release changes only how pages are
acquired:

| | before | after |
|---|---|---|
| domains accounted for | 33 | **44** |
| accuracy | 0.267 | **0.395** |
| macro-F1 | 0.191 | **0.262** |
| ECE | 0.219 | **0.210** |
| failures | silent, or `unknown` | every one named |

On the 33 domains the old pipeline returned at all, accuracy goes 0.267 → 0.407 and
macro-F1 0.191 → 0.301. The remaining gap to the 71.3% reported at training time is the
model, not acquisition; see `training/README.md`.

### Added

- **Bot walls are detected and recovered, not silently classified.** DataDome, Cloudflare,
  Akamai, Imperva and PerimeterX interstitials were previously classified as if they were
  the site — a ~1470-byte CAPTCHA stub whose only visible text is the domain name. They are
  now identified (`piedomains.blocking`) and the page is refetched from archive.org, which
  already holds it. Recovered rows carry `source: "archive"` and the realized
  `snapshot_timestamp`; the run report gains `by_source`.

  Detection is tiered on purpose. `reddit`, `walmart`, `tinyurl`, `quora` and
  `bankofamerica` all serve real pages while embedding reCAPTCHA, PerimeterX or a
  Turnstile widget, so an ambiguous marker only counts when the page also *looks* like an
  interstitial. Treating those as blocks would have discarded good classifications.

- **A capture older than `archive_max_age_days` (default 365) is refused** rather than
  passed off as the current page. A domain whose only captures are years old reports
  `cannot_classify` instead of being labeled from a page that no longer exists.

- **Refusal instead of a confident guess on empty pages.** Below `min_tokens` (default 30)
  the model returns its prior — `recreation` 0.31, `shopping` 0.21, `porn` 0.19 on empty
  input — which is where results like `facebook.com → porn` came from. Such rows now report
  `thin_content` and no category.

### Added
- **Run reports.** `classify()`, `classify_by_text()` and `classify_by_images()` now return
  `{"results": [...], "report": {...}}`. The report gives `total`/`classified`/`failed`,
  `by_reason`, `by_stage`, `elapsed_ms`, and `missing` — the explicit list of domains that
  produced no classification.
- **Outcome taxonomy** (`piedomains.outcomes`): every result row carries `status`,
  `stage` (`validate`/`fetch`/`process`/`infer`), a stable `error_code` and `retryable`,
  so failures across a large URL list can be grouped without string-matching.
- **Structured logging**: `PIEDOMAINS_LOG_FORMAT=json` emits JSON lines; `bind_context()`
  threads a `run_id` (plus `domain`/`stage`/`error_code`) through every record so logs join
  against the report. Human-readable text remains the default.
- `classify_domains` CLI gained `--report PATH`, prints a failure summary to stderr, and
  exits non-zero when any domain failed.

- **Archive snapshots now report what was actually fetched**: results and collection
  metadata carry `snapshot_timestamp` (the realized capture), not just the requested date.

### Changed
- **BREAKING**: the top-level `classify*` functions return a dict envelope rather than a
  bare list. Use `run["results"]` for the rows.
- **archive.org now goes through the [`wayback`](https://github.com/edgi-govdata-archiving/wayback)
  library** (CDX + Memento) instead of ~850 lines of hand-rolled availability-API calls,
  sleeps and toolbar stripping. Text is fetched raw via `id_` playback — no browser
  needed — and screenshots render via `if_`, which hides the Wayback toolbar while keeping
  archived CSS and images.
- **Only status-200 captures are used.** Previously an archived 301 or 404 was fetched and
  classified as though it were real content.
- The cache key now includes the archive date, so a live fetch and snapshots from
  different years no longer overwrite each other.
- Archive config replaced: `archive_cdx_rate_limit`, `archive_page_delay`,
  `archive_retry_on_429` and `archive_429_wait_time` gave way to `archive_window_days`,
  `archive_search_rate`, `archive_memento_rate`, `archive_retries`, `archive_backoff`,
  `archive_render_settle_ms` and `archive_screenshot_timeout`.

- `piedomains.__version__` is now derived from installed distribution metadata via
  `importlib.metadata`, per the fleet standard — no version string in source.
- **Publishing keeps the legacy `python-publish.yml` workflow on purpose.** This project's
  PyPI trusted publisher predates py-canon adoption and is keyed to that filename with
  environment `pypi`; OIDC claims reference the workflow *file*, so moving publishing into
  `release.yml` would break trusted publishing until the pypi.org config changes. The
  publish job is therefore stripped from `release.yml`. It also triggers on the tag rather
  than `release: published`, because releases created by the reusable workflow use
  `GITHUB_TOKEN`, and GitHub does not fire workflow triggers for `GITHUB_TOKEN` events.

### Removed
- `piedomains.archive_org_downloader` — dead in production (nothing in `src/` imported it)
  and a partial duplicate of `ArchiveFetcher`.

### Fixed
- **`networkidle` was losing whole sites.** Page loads waited for network quiet, which never
  arrives on a chatty page: `theverge`, `stackoverflow` and `weather.com` timed out entirely
  (3 of 10 popular sites tested) and `outlook.com` yielded **1** usable token against 414.
  Loads now wait for the DOM, settle briefly, then race a *capped* network-quiet window, so
  `nytimes.com` keeps the extra text it genuinely gains without the 20-second cliff.
- **Failed fetches were cached and silently reused.** `spotify.com` sat in the cache with 8
  usable tokens against 292 on a live refetch, so evaluation partly measured stale failures.
  A page that renders under `min_tokens` words now fails the fetch, and nothing is written.
- **A navigation timeout reached callers as `unknown`**, hiding the most common fetch failure
  and preventing the archive fallback from being tried at all.
- **Batch collection dropped `error_code` and `snapshot_timestamp`.** Only the single-domain
  path carried them, so every real run (anything over ten domains) reported a detected bot
  wall as `unknown` and gave no way to tell which capture an archive batch used.
- `archive.org` being rate-limited no longer hardens into a terminal `cannot_classify`.
  Throttling says nothing about the domain, so that verdict stays retryable.
- The archive toolbar stripper matched **nothing**: `find_all(["script","link","div"],
  attrs={"src":…, "href":…})` requires *both* attributes to match, so a `<script src=…>`
  never matched. Moot now that `id_` returns the raw capture.
- A failed screenshot no longer reports an `image_path` pointing at a file that does not
  exist, which made downstream image classification fail on a missing file.
- Archived screenshots no longer stall on "waiting for fonts to load" — fonts, media,
  websockets and manifests are blocked during the archive render.
- Adopted the py-canon packaging standard: `src/` layout, ruff-only linting,
  pyright type checking, PEP 735 dependency groups, and reusable CI/docs/release
  workflows.
- Version is now derived from the git tag via `uv-dynamic-versioning` rather than
  a static `project.version`.

### Fixed
- `classify_domains` console script pointed at a nonexistent module
  (`piedomains.domain:main`) and could never run. Implemented the CLI.
- `pytest` no longer forces coverage reports on every local run.

## [0.6.0] - 2025-12-17

### 💥 BREAKING CHANGES
- **API Modernization**: Complete removal of DataFrame outputs in favor of pure JSON responses
- **Deprecated Method Removal**: Removed `collect_data()` → Use `collect_content()`
- **Deprecated Parameter Removal**: Removed `latest_models` → Use `latest`
- **Deprecated Alias Removal**: Removed `classify_from_data()` → Use `classify_from_collection()`
- **No Backward Compatibility**: Clean break from v0.5.x for cleaner, maintainable codebase

### 🎯 API Improvements
- **Consistent Parameter Naming**: Unified `latest` parameter across all classification methods
- **JSON-Only Responses**: All methods now return `List[Dict]` with consistent schema
- **Separated Workflow**: Clear distinction between data collection and inference phases
- **Method Naming**: More intuitive method names following verb-noun patterns

### 📋 Comprehensive Documentation
- **JSON Schema Documentation**: Complete schema definitions for all API responses
- **Field Documentation**: Detailed field descriptions with data types and examples
- **Supported Categories**: Full list of 41 Shallalist categories with examples
- **Updated Examples**: All examples updated to demonstrate new JSON-only API

### 🧪 Testing & Quality
- **Updated Test Suite**: All tests migrated to new API methods and JSON expectations
- **Linting Compliance**: Full `ruff` compliance with automatic formatting
- **Example Updates**: All demonstration scripts updated for new API
- **Documentation Sync**: README, examples, and docstrings fully synchronized

### 🏗️ Code Quality
- **Removed Dead Code**: Eliminated all deprecated compatibility shims and warnings
- **Cleaner Imports**: Removed unused imports and circular dependency risks
- **Consistent Error Messages**: Standardized error messages and exception handling
- **Type Consistency**: Better type hints and consistent return types

### 🚀 Migration Guide
For users upgrading from v0.5.x:

```python
# OLD (v0.5.x) - No longer supported
result = classifier.classify(domains)
df = pd.DataFrame(result)  # DataFrame access
data = classifier.collect_data(domains)  # Deprecated method
classifier.classify_from_data(data, latest_models=True)  # Deprecated parameter

# NEW (v0.6.0) - Required changes
results = classifier.classify(domains)  # Returns List[Dict] directly
collection = classifier.collect_content(domains)  # New method name
classifier.classify_from_collection(collection, latest=True)  # New parameter name
```

## [0.5.0] - 2025-12-17

### 🚀 Major Features
- **Playwright Migration**: Complete migration from Selenium to Playwright for modern web content extraction
- **Unified Content Pipeline**: Text extraction and screenshots now use the same Playwright pipeline for better consistency
- **Docker Security Integration**: Full Docker containerization with security sandbox for safe domain analysis
- **Performance Improvements**: 12.8x performance boost through parallelization (13.2s → 1.0s per domain)

### ⚡ Performance & Architecture
- **Modern Web Content Handling**: Playwright-based fetching with resource blocking for videos and heavy content
- **Parallel Processing**: Unified content extraction with async/sync compatibility patterns
- **Resource Blocking**: Automatic blocking of video/media content for faster processing
- **Browser Context Management**: Efficient browser reuse with proper cleanup

### 🛡️ Security & Sandbox
- **Secure Classification Scripts**: New `secure_classify.py` with Docker isolation and read-only filesystem
- **Container Sandbox**: Pre-built Docker images with security constraints (2GB RAM, 2 CPU, read-only)
- **Non-root Execution**: All container operations run as non-root playwright user (uid=995)
- **Resource Isolation**: Tmpfs mounts for temporary data with proper permission management

### 🐳 Docker & DevOps
- **Production-Ready Containers**: Optimized Dockerfile with pre-installed Playwright browsers
- **Rancher Desktop Support**: Full compatibility with Rancher Desktop for local development
- **Entrypoint Automation**: Smart browser installation detection and runtime optimization
- **Multi-stage Builds**: Efficient Docker builds with proper layer caching

### 🔧 API & Developer Experience
- **Backwards Compatibility**: Maintained full API compatibility despite internal Playwright migration
- **Enhanced Error Handling**: Improved error messages and debugging information
- **Comprehensive Logging**: Detailed logging throughout content extraction pipeline
- **Security Validation**: Input sanitization and path traversal protection

### 📦 Project Structure
- **Reorganized Examples**: Moved Docker files and Streamlit demo to examples/ directory
- **Cleaned Dependencies**: Updated pyproject.toml with Playwright dependencies
- **Documentation**: Updated README and examples for new Playwright-based workflow

### 🔄 Breaking Changes
- **Selenium Removal**: Complete removal of Selenium dependencies (clean break, no backward compatibility)
- **Deprecated Methods**: Legacy `get_driver()`, `save_image()`, and `extract_images()` methods marked as deprecated

### 🐛 Bug Fixes
- **URL Normalization**: Fixed URL handling for domains without http/https protocol
- **JavaScript Errors**: Resolved regex syntax errors in browser-based text extraction
- **Container Permissions**: Fixed tmpfs mount permissions for secure sandbox execution
- **Browser Detection**: Improved browser installation detection in Docker environments

### 📊 Benchmarks
- **Standard Container**: 9.41 seconds total processing time
- **Sandbox Container**: 7.47 seconds (20.6% faster due to optimized configuration)
- **Batch Processing**: 5 seconds average per domain in batch mode
- **Container Startup**: Minimal overhead (~1-2 seconds)

## [0.4.2] - 2025-12-15

### Fixed
- **Dependency Management**: Removed `_has_llm` anti-pattern and implemented proper Python dependency management via pyproject.toml
- **BeautifulSoup Warning**: Fixed deprecation warning by replacing `text=True` with `string=True` in text processor
- **Pytest Warnings**: Added missing `performance` marker to pytest configuration to eliminate unknown mark warnings
- **LLM Classifier**: Fixed duplicate `max_tokens` parameter error in connection test

### Changed
- **Documentation Links**: Updated all references from ReadTheDocs to GitHub Pages (https://themains.github.io/piedomains/)
- **PyPI Links**: Updated PyPI badge to use current domain (pypi.org instead of pypi.python.org)
- **README**: Streamlined documentation by removing editorial content and marketing language, focusing on minimal practical instructions

### Improved
- **Code Quality**: All tests now run without warnings (eliminated 3 targeted warnings)
- **Package Building**: Resolved build conflicts and ensured clean package compilation
- **Link Verification**: All documentation and package links verified as working

## [0.4.0] - 2025-12-15

### 🚨 Breaking Changes
- **REMOVED**: Complete removal of legacy API functions (`pred_shalla_cat()`, `pred_shalla_cat_with_text()`, `pred_shalla_cat_with_images()`, `pred_shalla_cat_archive()`)
- **REMOVED**: Dropped Python 3.10 support - now requires Python 3.11+
- **MOVED**: Tests and notebooks relocated from `piedomains/` subdirectories to project root

### ✨ Added
- **Modern Python 3.11+ Features**: Full adoption of PEP 604 union syntax (`str | None` instead of `Union[str, None]`)
- **Enhanced Logging**: Replaced all `print()` statements with proper `logger` calls for better debugging
- **Improved Code Quality**: Comprehensive ruff linting with auto-fixes applied

### 🔧 Changed
- **Type Hints**: Modernized all type annotations to use Python 3.11+ union syntax (`|`)
- **Import Structure**: Added `from __future__ import annotations` for cleaner type hints
- **Project Structure**:
  - Moved `piedomains/tests/` → `tests/`
  - Moved `piedomains/notebooks/` → `notebooks/`
- **Configuration**: Enhanced error handling with proper logging in config validation

### 📚 Documentation
- **Updated README**: Removed legacy API examples and migration guides
- **Cleaned CLAUDE.md**: Updated test paths and removed backward compatibility references
- **Modernized Examples**: Updated all example scripts to use new API only

### 🧹 Removed
- **LEGACY_API.rst**: Completely removed legacy documentation
- **Archive Support Legacy Functions**: Removed old archive functionality implementations
- **Backward Compatibility**: No more deprecation warnings or legacy function wrappers

### 🔧 Development
- **Ruff Integration**: Full code formatting and linting with modern standards
- **Test Suite**: All 99 tests passing with updated mocking for new logging approach
- **Python 3.11+ Only**: Updated all tooling configs (black, ruff, mypy) for Python 3.11+

This release represents a major cleanup and modernization of the codebase, removing all legacy functionality and fully embracing Python 3.11+ features. Users must migrate to the modern `DomainClassifier` API.

## [0.3.4] - 2025-09-02

### Removed
- Eliminated `safe_import_pandas` helper and related dependency checks.

### Changed
- Reverted pandas and NumPy requirements to the 1.x series to clarify supported environments.

## [0.3.3] - 2025-09-01

### Added
- **Continuous Deployment**: Introduced GitHub Actions workflow for automated PyPI publishing.

## [0.3.2] - 2025-09-01

### Fixed
- **Critical Dependency Issue**: Fixed numpy/pandas binary incompatibility error on installation
  - Updated pandas from `==1.4.2` to `>=1.5.0,<3.0.0` for better compatibility
  - Relaxed dependency constraints to use compatible ranges instead of exact pins
  - Prevents `ValueError: numpy.dtype size changed` error on fresh installations

### Enhanced
- **HTTP Performance**: Added connection pooling with `PooledHTTPClient` for batch operations
- **Critical Integration Tests**: Added comprehensive test suite for security and edge cases
- **Documentation**: Updated architecture documentation in CLAUDE.md

### Dependencies Updated
- pandas: `==1.4.2` → `>=1.5.0,<3.0.0`
- scikit-learn: `==1.5.0` → `>=1.3.0,<2.0.0`
- Other dependencies: Changed from exact pins to compatible ranges for better ecosystem compatibility

## [0.3.1] - 2025-09-01

### Documentation
- **README Overhaul**: Complete rewrite with modern, quickstart-focused approach
  - 3-line quickstart example for immediate use
  - Clear migration guide from old API to new DomainClassifier
  - Prominent examples for all classification methods (text, images, combined)
  - Archive.org historical analysis prominently featured
  - Batch processing examples and performance guidelines
  - Moved legacy API documentation to LEGACY_API.rst for reference
- **User Experience**: Much clearer onboarding and usage examples

## [0.3.0] - 2025-09-01

### 🚀 Major API Overhaul - Modern, Intuitive Interface

### Added
- **New Modern API**: Complete redesign for better user experience
  - `DomainClassifier` class with intuitive methods: `.classify()`, `.classify_by_text()`, `.classify_by_images()`
  - `classify_domains()` convenience function for quick usage
  - Integrated archive.org support (no separate functions needed)
  - Batch processing with progress tracking via `.classify_batch()`
  - Consistent parameter naming: `domains` instead of `input`
  - Better error handling and logging throughout
- **Modular Architecture**: Complete code reorganization
  - `piedomains/classifiers/`: Focused classification modules (TextClassifier, ImageClassifier, CombinedClassifier)
  - `piedomains/processors/`: Content processing utilities (TextProcessor, ContentProcessor)
  - Eliminated monolithic 974-line piedomain.py into maintainable modules
  - Clear separation of concerns and better testability
- **Enhanced Testing Suite**: 85+ comprehensive tests
  - `test_011_new_api_integration.py`: New API functionality testing
  - `test_012_archive_functionality.py`: Archive.org integration testing
  - `test_013_performance_benchmarks.py`: Performance and scalability testing
  - Mock-based testing for reliable CI/CD
  - Performance benchmarking and memory usage monitoring
- **Improved Documentation**:
  - New quickstart-focused README with 3-line setup
  - Comprehensive API examples and migration guide
  - `examples/new_api_demo.py`: Interactive demonstration script

### Changed
- **API Interface**: Modern, class-based design replacing function-based approach
  - DateTime support for archive dates (accepts both strings and datetime objects)
  - Progress tracking for batch operations
  - Automatic cache directory management
  - Integrated fetcher architecture (LiveFetcher/ArchiveFetcher)
- **Code Quality**: Significantly improved maintainability
  - Type hints throughout new codebase
  - Comprehensive error handling
  - Resource management and cleanup
  - Memory-efficient batch processing

### API Modernization
- **Modern Interface**: New class-based design for better usability
- **Import Compatibility**: Clean, modern import structure
  ```python
  # Modern API
  from piedomains import DomainClassifier

  # New API available
  from piedomains import DomainClassifier
  ```

### Performance
- **Batch Processing**: Efficient handling of large domain lists
- **Caching**: Improved cache management and directory structure
- **Memory Management**: Better resource cleanup and optimization
- **Scalability**: Tested with 1000+ domain batches

### Developer Experience
- **Better Error Messages**: More descriptive error handling
- **Type Safety**: Full type hints for better IDE support
- **Logging**: Structured logging throughout application
- **Testing**: Comprehensive test coverage for all new functionality

## [0.2.1] - 2025-09-01

### Changed
- **Repository Organization**: Improved code structure and organization
  - Moved test/demo scripts from root directory to `examples/` folder
  - Cleaned up build artifacts (`build/`, `dist/`, `*.egg-info/`)
  - Added `examples/README.md` with usage instructions
  - Updated `.gitignore` to prevent future clutter with better patterns

### Documentation
- Enhanced documentation structure for better maintainability
- ReadTheDocs configuration optimized for reliable builds

## [0.2.0] - 2025-09-01

### Added
- **Archive.org Historical Classification**: New functionality for analyzing historical website content
  - Support for point-in-time analysis using 'YYYYMMDD' date format
  - Automatic discovery of closest available snapshots to target dates
  - Modular fetcher architecture with `BaseFetcher`, `LiveFetcher`, and `ArchiveFetcher` classes
- **Enhanced URL Support**: Improved handling of full URLs vs domain names
  - Better URL parsing and domain extraction
  - Support for URLs with paths, ports, and protocols
  - Archive URL construction and validation
- **Testing Infrastructure**: Comprehensive test suite for archive functionality
  - Tests for 10 major domains across different time periods (2005-2020)
  - Archive content fetching and processing validation
  - Integration tests for historical content classification

### Changed
- Extended main API in `domain.py` to export new archive functions
- Updated `__init__.py` to include archive functions in public API
- Enhanced documentation with archive.org usage examples

### Technical Details
- Archive snapshots fetched via direct web.archive.org URLs
- Automatic HTML content cleaning to remove archive.org wrapper elements
- Selenium WebDriver support for archived page screenshots
- Compatible with existing caching and batch processing features

## [0.1.0] - 2024-08-30

### Added
- **Configuration Management**: New `config.py` module with environment variable support
  - Configurable timeouts, retry settings, batch sizes, and WebDriver options
  - Environment variables for customization (e.g., `PIEDOMAINS_HTTP_TIMEOUT`)
- **Context Managers**: New `context_managers.py` module for resource management
  - WebDriver context manager for automatic cleanup
  - Temporary directory and file management
  - Error recovery context with logging
  - ResourceManager class for comprehensive cleanup
- **Domain Validation**: Robust domain name validation with regex patterns
  - Protocol handling (http/https)
  - Domain normalization
  - Invalid domain filtering and reporting
- **Batch Processing**: Memory-efficient processing for large domain lists
  - Configurable batch sizes
  - Memory management with tensor cleanup
  - Progress tracking and logging
- **Retry Logic**: Exponential backoff for network requests
  - Configurable max retries and delay
  - HTTP and WebDriver error recovery
- **Enhanced Logging**: Structured logging throughout the application
  - INFO, DEBUG, WARNING, and ERROR levels
  - Operation progress tracking
  - Error details and context
- **Comprehensive Test Suite**: 6 new test modules added
  - Domain validation tests
  - Text processing tests
  - Error handling tests
  - Utility function tests
  - Configuration system tests
  - Context manager tests

### Changed
- **Version Bump**: 0.0.19 → 0.1.0 (minor version due to significant improvements)
- **Development Status**: Alpha → Beta (improved stability and features)
- **Type Hints**: Standardized all `string` type hints to `str`
- **Error Handling**: Enhanced with specific exception types and better recovery
- **Documentation**: Comprehensive docstrings following Python conventions
- **Dependencies**: Added webdriver-manager for automatic ChromeDriver management
- **Console Script**: Fixed entry point path (`piedomain:main` → `piedomains.domain:main`)

### Fixed
- **Security**: Fixed unsafe tar extraction vulnerability in `utils.py`
- **Logic Error**: Resolved undefined `args.type` reference in main function
- **Hard-coded Paths**: Removed hard-coded ChromeDriver path dependency
- **Memory Leaks**: Added proper tensor and resource cleanup
- **Resource Management**: WebDriver instances now properly closed in all cases

### Security
- **Path Traversal Protection**: Fixed tar extraction to prevent malicious archives
- **Input Validation**: Added domain name validation to prevent injection attacks

### Performance
- **Memory Optimization**: Batch processing with memory management
- **Resource Cleanup**: Automatic cleanup of temporary files and WebDriver instances
- **Tensor Management**: Proper cleanup of TensorFlow tensors to prevent memory leaks

## [0.0.19] - Previous Release
- Legacy version with basic functionality
