# Training and evaluation

Scripts for measuring the current models and for retraining them. Nothing here
is imported by the package; `torch` and `transformers` live in the `train`
dependency group so installing `piedomains` does not pull them.

```bash
uv sync --group train
```

## They ship with the package

Every accuracy figure in the README comes out of these scripts, and a number
nobody can re-run is a number taken on faith. So they install alongside the
package rather than living only in this repository — `pip install piedomains` is
enough to reproduce any published claim.

```bash
classify_domains --training-scripts     # prints where they landed
cd "$(classify_domains --training-scripts)"
python evaluate.py --method text --out /tmp/eval.json
```

From a checkout they resolve here instead, so the same commands work either way.
`tests/test_cli.py` fails if any script behind a published number stops shipping.

## Why retrain

Measured, not assumed — run `evaluate.py` yourself and see:

| | reported at training time | measured on `tests/eval/labels.csv` |
|---|---|---|
| text model | 71.3% accuracy | **accuracy 0.395, macro-F1 0.262** |
| image model | 52.9% accuracy | labels Khan Academy and Yahoo as `porn` |

The text numbers are after the acquisition work, and that work is most of the
movement so far — 0.267/0.191 before it, on the same labels and the same model.
Fixing how pages are fetched was worth about +0.13 accuracy; the remaining gap to
0.713 is the model, which is what the rest of this directory is for.

Two further findings from that run:

- **Calibration is inactive.** All 39 pickled isotonic calibrators unpickle
  under scikit-learn 1.9 and then predict `NaN`, so every one is discarded and
  reported confidences are raw model outputs. Temperature scaling replaces them.
- **Shallalist is gone.** The taxonomy was discontinued in 2022, so labels
  cannot be refreshed from source. UT-Capitole (UT1) is the maintained
  successor and is what `download_corpus.py --set ut1` fetches.

## Pipeline

### 1. Evaluate what exists

```bash
uv run python evaluate.py --method text --out baseline.json
uv run python evaluate.py --method images
uv run python evaluate.py --method combined
```

Reports accuracy, macro-F1, per-class precision/recall, top confusions, and ECE.
Content is cached under `--cache-dir`, so repeat runs need no network.

**No accuracy claim should be added to any doc without a number from this.**

### 2. Fetch corpora

```bash
uv run python download_corpus.py --list                      # sizes first
uv run python download_corpus.py --set labels  --out data/   # ~10MB, start here
uv run python download_corpus.py --set shallalist_all --out data/   # ~18GB
uv run python download_corpus.py --set screenshots    --out data/   # ~48GB
uv run python download_corpus.py --set ut1            --out data/   # fresh labels
```

Downloads resume with HTTP Range and verify every part's published MD5, which
matters at 2.15GB per part. Split tarballs are reassembled automatically.

Two Dataverse quirks the script handles, both of which cause confusing checksum
failures otherwise: tabular files (`.tab`, `.csv`) are served in a *converted*
form unless you ask for `format=original`, and the reported `filesize` describes
that converted copy rather than the original.

Total catalog is ~75GB. Check free disk before starting.

### 3. Prepare text

```bash
uv run python download_corpus.py --set labels --out data/labels   # ~10MB
uv run python prepare_text.py \
    --corpus data/corpus/shallalist_all.tar.gz \
    --out data/prepared --max-per-class 2000
```

**Do not extract the tarball.** It is 18GB compressed and expands past 47GB,
which will fill a normal disk — it took this one to 100% and had to be killed
mid-run. `prepare_text.py` streams it instead; every document is read once
either way, so streaming costs nothing. A pre-unpacked `<category>/*.html` tree
is still accepted if you have one.

**Labels do not come from the tarball.** It is flat —
`shallalist_all/<domain>.html`, no category anywhere in the path — and
`screenshot-index.tab` carries only `index,full_domain`. The original notebooks
fetched `<category>/domains` lists from the `cbuijs/shallalist` GitHub mirror,
and **that repository is gone**; Shallalist was discontinued in 2022.
`Azothyran/ShallalistMirror` is a surviving copy with all 74 category
directories, and is what the script reads. Fetched lists are cached under
`--label-cache`, so the network is hit once.

Reproduces the original run's filtering, which is why the model has 39 classes
and not the 73 in `shallalist_cats.txt`: `chat`, `hacking` and `webtv` are
dropped by name, then any category with fewer than 100 documents, then any
document under 6 tokens. Shallalist nests (`sports`,
`finance/banking`); those collapse to their parent, which is exactly how 74 raw
categories become 39 — the seven parents with no directory of their own
(`automobile`, `education`, `finance`, `hobby`, `recreation`, `science`, `sex`)
are the tell. `--keep-subcategories` opts out.

`--max-per-class` caps documents per class. The corpus is long-tailed and only
~750k of the 1.5M labeled domains appear in it at all, so the realistic yield
is **34,627 documents across the 39 classes** — `education` 1,506 at the head,
`military` 85 at the tail.

Deduplication runs on page text **before** the domain prefix is added. Doing it
after makes every copy of shared navigation chrome look unique, because each
carries a different prefix — that is a real trap, and the reason the step is
ordered this way.

Writes `train/val/test.jsonl` (80/10/10) plus `labels.json`.

### 4. Train

```bash
uv run python train_text.py --data data/prepared --out models/text-v2
uv run python train_text.py --data data/prepared --out models/text-v2 --resume
```

Fine-tunes [mmBERT](https://github.com/JHU-CLSP/mmBERT) with a pooled CLS head.
Multilingual on purpose — but that only became real once `filter_non_english` was
turned off.

**Check `filter_non_english` before training anything.** It keeps only words in
NLTK's `words` corpus, a Webster's-era dictionary with no brand names and no
inflected forms. It was on by default through v0.8.0, which meant a multilingual
encoder was trained and served on text with every non-English word already
deleted. On *English* pages it discards 39.8% of tokens: `bbc.com` loses
`america`, `american`, `accuses` and `acclaimed`; other pages lose `spotify`,
`facebook`, `download` and `email` — the tokens that identify a site.

Its effect on the corpus is not marginal:

| | filter on | filter off |
|---|---|---|
| training documents | 27,702 | 34,464 |
| median words per document | 73 | 148 |
| mean words per document | 121 | 228 |

With it on, half of all documents were *shorter* than the 128-token budget the
model reads. Train/serve parity means both sides read the same config, so
changing it is a retrain rather than a config tweak.

**`mmBERT-small` is the default, on a measurement.** On an M4 with 16GB unified
memory:

| model | params | s/step | min/epoch |
|---|---|---|---|
| `mmBERT-base` @ len 256, bs 16 | 308M | 11.42 | 329 |
| `mmBERT-base` @ len 128, bs 32 | 308M | 10.74 | 155 |
| **`mmBERT-small` @ len 128, bs 32** | **141M** | **1.45** | **21** |

A 7x gap for 2.2x the parameters is memory pressure, not compute — base plus
Adam states does not fit comfortably. On a real GPU base is the better model:
pass `--model jhu-clsp/mmBERT-base --max-length 256`.

Checkpoints every epoch and `--resume` picks up the newest, so a dropped session
costs one epoch rather than the run. Early stopping is on val macro-F1, not
accuracy — the class distribution is long-tailed and accuracy flatters a model
that only learns the head.

### 5. Calibrate

```bash
uv run python calibrate.py --model models/text-v2 --data data/prepared
```

Temperature scaling fitted on the **validation** split with LBFGS: one scalar,
`softmax(logits / T)`. Fitting on train would return T ≈ 1 and calibrate
nothing, since the model has already memorized it.

This replaces 39 per-class `IsotonicRegression` pickles that had three separate
problems: they were applied elementwise and never renormalized, so `confidence`
was not a probability and argmax was not the argmax of any distribution; they
are unpinned joblib pickles, so they became a version-compatibility surface; and
via that surface they had stopped working entirely — every one unpickles under
scikit-learn 1.9 and then predicts `NaN`, so all 39 were silently discarded at
load. Writes `calibration.json` and reports ECE before and after.

## Files

| File | Status |
|---|---|
| `metrics.py` | done — macro-F1, per-class P/R, confusions, ECE |
| `evaluate.py` | done — scores a labeled set, writes JSON |
| `download_corpus.py` | done — resumable, checksum-verified |
| `prepare_text.py` | done — filtering reproduced from notebooks/04 |
| `train_text.py` | done — mmBERT fine-tune, resumable, early stopping |
| `calibrate.py` | done — temperature scaling on val, text or image |
| `taxonomy.py` | done — Shallalist to the 47-class label set |
| `prepare_images.py` | done — streams the screenshot tarballs, resizes to 224px |
| `train_image.py` | done — ViT fine-tune, fully unfrozen |
| `fuse.py` | done — fits late fusion, gates on beating text alone |
| `kaggle/train_image_kaggle.py` | done — the whole image pipeline on Kaggle's free tier |

The `notebooks/` directory holds the original Colab pipeline that produced the
shipped models. It is kept for provenance; the paths in it are Colab-specific
(`/content/drive/MyDrive/...`) and it is excluded from linting.


## 6. The image model

Run it on [Kaggle](https://www.kaggle.com/code): 30 GPU-hours a week free, 12-hour
sessions, 200 GB of dataset storage. The job needs 3–5 hours, so it costs nothing. Push
it with `kaggle/push_kernel.py`, or paste the output of
`uv run python src/piedomains/training/kaggle/push_kernel.py --print` into a notebook
with Accelerator set to GPU and Internet on. Paste that output, not
`kaggle/train_image_kaggle.py` itself: the kernel imports the GPU check it shares with
the other kernels, and only the built script carries it inline.

**Never download the whole corpus.** It is 47.58 GB across 28 tarballs — more than
Kaggle's 20 GB persistent volume and, on the machine this was written on, more than the
free disk. The notebook fetches one tarball at a time, streams it through
`prepare_images.py` to write 224px copies, and deletes it before fetching the next. Peak
disk is one tarball plus the growing resized set.

Publish that resized set as a Kaggle Dataset when it finishes. Later sessions mount it
read-only and skip straight to training, which matters because the 12-hour session cap
will interrupt you at least once.

```bash
uv run python -m piedomains.training.prepare_images --corpus data/corpus --out data/images-224
uv run python -m piedomains.training.train_image --data data/images-224 --out models/image-v1
uv run python -m piedomains.training.calibrate --model models/image-v1 \
    --data data/images-224 --modality image
```

### Fusion, and the bar it has to clear

```bash
uv run python -m piedomains.training.fuse \
    --text models/text-v4 --image models/image-v1 \
    --text-data data/prepared-taxonomy --image-data data/images-224
```

Both models are calibrated first, because averaging an uncalibrated softmax against a
calibrated distribution is exactly what the original package did — and why its "ensemble"
could not change an answer. Weights are fitted on the 26,280 domains that have both a
page and a screenshot, not assumed to be 0.5.

`fuse.py` exits non-zero when fusion fails to beat text alone. **Text alone is accuracy
0.725 / macro-F1 0.705.** If fusion does not clear it, image classification ships opt-in
with that number in the README rather than because we built it.

### What a 224px screenshot can say

Not much text — a page is unreadable at that resolution, so the model sees layout, color
and gross structure. If image-only macro-F1 is poor, resolution is the first lever
(`--size 384`, roughly 3× the compute), not more epochs.

Also worth knowing: the screenshots are 2022 captures and inference runs on today's
pages. Visual design ages faster than prose, so expect the image model to transfer worse
than its held-out score suggests. The evaluation set is the check, since its screenshots
were taken by our own pipeline this week.

## US government websites

This separate binary model uses words and adjacent word pairs in English
homepage text. Topic prediction still uses the original taxonomy. A score
indicates similarity to a listed government site. Human review remains
necessary for ownership decisions.

The training set contains 388 government examples and 262 comparison sites.
The positives include 158 municipal .gov pages identified through
[UScityURL](https://github.com/caimeng2/UScityURL) by Meng Cai, Huiqing Huang
and Travis Decaminada ([2023](https://doi.org/10.1177/23998083231190961),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), 178 further
[CISA](https://github.com/cisagov/dotgov-data) sites from six government
types, and 52 [GSA](https://github.com/GSA/govt-urls) listings outside .gov.
We normalized addresses, sampled root URLs and used the listings as labels.
The comparison pages come from US business, community, news, political and
civic categories in Curlie (Figshare 19406693 v5). These labels can be wrong.
For example, a politics listing led to the San Diego County District Attorney.

Of 2,370 distinct registered domains, 1,262 yielded usable unique text.
We excluded moves outside the original host and its www variant. Input is
the first MiB of HTML, including navigation, with scripts, forms and hidden
elements removed. We cap text at 40,000 characters, remove address tokens,
and exclude short pages and common parking or bot notices. We selected
the cutoff to flag at most 5% of validation comparison pages (6 of 124).
The 44 validation municipal sites did not determine the threshold.

The test uses separate registered domains. Municipal sites were sampled from
ten held-out states among addresses missed by the existing rules and lists.
Federal GSA records were split by agency where known. Agencies, templates
and states can recur across sources. All test positives are outside .gov.
Results compare three models on the same readable pages at the same validation
flag budget. The first model uses the earlier municipal training sample.
The next adds CISA positives and civic comparisons. The last adds GSA positives.

| Listed group | Municipal | Broader .gov | With GSA |
|---|---:|---:|---:|
| Municipal | 95/98 | 97/98 | 97/98 |
| County | 24/24 | 24/24 | 24/24 |
| State | 10/30 | 14/30 | 23/30 |
| Tribal | 20/34 | 32/34 | 32/34 |
| Regional | 32/37 | 35/37 | 35/37 |
| Federal | 2/15 | 7/15 | 6/15 |
| Comparison | 13/206 | 13/206 | 15/206 |

These are exploratory flags on source labels. They do not measure population
precision. The 238 readable government listings came from 509 attempts and
the 206 readable comparisons from 340. The original page text is not distributed.

To retrain, supply JSON lines with host, text, binary label (1 for government)
and split (train, validation or test). Keep related hosts in one split.
The exporter checks every portable score against scikit-learn and stores only
the vocabulary, weights, intercept and cutoff as compressed JSON.

```bash
uv run --group train python -m piedomains.training.government inputs.jsonl government.json.gz --predictions scores.csv
```

## International government websites

Use `--model international` with the training command above and supply a
`country` field on each input row. Save the compressed output as
`government-intl.json.xz` beside the US weights. The two models train
independently and their margins have different scales.

The international sample pairs [Govdirectory](https://www.govdirectory.org/)
listings from the November 2026 govdomains archive with Curlie categories
under the same country suffix. Page-specific listings were excluded. Each
registered domain appears once. The reference labels come from directories,
so shared platforms, changed operators and public organizations in comparison
categories can complicate interpretation. Many listings are municipalities.

Training countries were Austria, Bulgaria, Czech Republic, Denmark, Germany,
Indonesia, Japan, the Netherlands, the Philippines, Portugal, South Africa
and Sweden. We reserved separate domains within each country for validation
and testing. Belgium, Finland, New Zealand, Norway, Poland and Switzerland
were excluded from training and cutoff selection. A further sample of news,
political and association sites tests potential false alarms.

The classifier uses Unicode letters and spaces with three- and four-character
TF-IDF features. Within each country, the two training labels receive equal
total weight to account for differences in the share of pages retrieved.
The classifier declines pages with fewer than 150 letters or fewer than 70
distinct three-character sequences. The cutoff limits comparison flags to
5% in validation. A new language can have little overlap with the training
vocabulary even if its script is represented.

The first model trained on 12 countries found 114 of 119 government listings
on new domains from those countries. In the six countries excluded from
training it flagged 111 of 204 government listings and 2 of 160 comparisons.
This included only 2 of 46 Finnish and 2 of 17 Polish government listings.

After seeing these results we added training and validation examples from the
six countries using the original hash order within country and label. The
packaged model trained on 405 government and 329 comparison pages across all
18 countries. We reserved 106 and 79 for validation. On the remaining
government listings from the six countries, the count rose from 31 to 49
of 53. Comparison flags rose from 1 to 3 of 48. These comparisons are exploratory.
The separate news, political and association sample drew 13 flags in 112
readable sites, including the Bulgarian ombudsman in the politics category.

We then froze the weights and drew 225 new government listings and 225 new
comparison addresses from unused registered domains that did not match
govdomains hostname rules. We could form new pairs in 15 countries, with
no remaining eligible pairs in Germany, Japan or Poland. These are new sites
from the same directories. They share selection criteria and may share
templates with the training data.

| Final check | Usable / sampled | US model flags | International flags |
|---|---:|---:|---:|
| Govdirectory | 166/225 | 136 | 152 |
| Curlie | 143/225 | 67 | 6 |

The US model abstained on 10 and 8 of these readable pages respectively.
The counts measure agreement with directory membership. Country suffixes are
a proxy for location. Some public enterprises present themselves like private
businesses, and some comparison sites belong to public bodies.
