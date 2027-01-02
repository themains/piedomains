#!/usr/bin/env python3
r"""Build an evaluation set of popular domains labeled by UT1.

**Why this exists.** ``tests/eval/labels.csv`` is a few dozen domains labeled by hand,
too few to say whether a change helps any one class. UT-Capitole's blacklists (UT1) are
the maintained successor to Shallalist and label millions of domains; crossed with the
Tranco top million they give thousands of *popular* domains with a label this project did
not produce.

**What keeps it honest.**

* Only domains outside the training split (:func:`splits.is_held_out`) are kept, so no
  domain the model trained on can be scored. The split hashes the full name, so
  ``forum.spiegel.de`` can be in training while ``spiegel.de`` is held out; a domain
  related that way to a training-split domain of the corpus is dropped too.
* A domain UT1 also lists as a threat or as having changed hands
  (:data:`UT1_DISQUALIFYING`) is dropped: its mapped label likely describes a past owner.
* Only UT1 categories with a clear piedomains equivalent are mapped (:data:`UT1_TO_OURS`).
  A domain UT1 places in two mapped classes that disagree is dropped, not resolved.
* Selection within a class is by SHA-256 of the domain, a pure function, so the same
  inputs always give the same set without a seed.

**What it cannot do.** UT1 is a filtering list, so it covers what filters care about
(adult, gambling, shopping, social networks) and almost none of the topic classes
(automobile, science, government). Those stay with Curlie
(:mod:`validate_curlie`). UT1 entries also go stale: a domain listed as ``adult`` years
ago may now be parked, so read ``parked`` and ``unavailable`` predictions as possible label
rot rather than model error.

**Source and license.** UT1 is compiled by Fabrice Prigent at Université Toulouse
Capitole (https://dsi.ut-capitole.fr/blacklists/) and licensed CC BY-SA 4.0. The CSV
this writes is a derived work: UT1 categories mapped to piedomains classes, intersected
with Tranco and filtered as above. Its header says so.

Usage (``screenshot-index.tab`` comes with ``download_corpus.py --set labels``)::

    uv run python -m piedomains.training.build_ut1_eval \\
        --ut1 data/ut1/blacklists --tranco data/tranco-GQ5JK.csv --tranco-id GQ5JK \\
        --ut1-date 2026-12-08 --corpus data/screenshot-index.tab \\
        --reviewed tests/eval/ut1_reviewed.csv \\
        --per-class 200 --out tests/eval/ut1_tranco.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from .splits import is_held_out

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

#: UT1 category directory to piedomains class. Left out on purpose: ``filehosting``
#: (file lockers, not software downloads), ``sect`` (cults, not religion), ``webhosting``
#: (hosting is not what Shallalist meant by ``isp``), ``audio-video`` (movies or music,
#: ambiguous), ``educational_games`` (games or education, ambiguous), and every category
#: with no piedomains equivalent (``chat``, ``warez``, ``hacking``, ``violence``, ...).
UT1_TO_OURS: dict[str, str] = {
    "adult": "adult",
    "porn": "adult",
    "astrology": "fortunetelling",
    "associations_religieuses": "religion",
    "bank": "finance",
    "cooking": "cooking",
    "dating": "dating",
    "download": "downloads",
    "drugs": "drugs",
    "financial": "finance",
    "forums": "forum",
    "gambling": "gamble",
    "games": "games",
    "jobsearch": "jobsearch",
    "press": "news",
    "radio": "radiotv",
    "shopping": "shopping",
    "shortener": "urlshortener",
    "social_networks": "socialnet",
    "sports": "sports",
    "webmail": "webmail",
}


#: UT1 categories that disqualify a domain whatever else it is listed under: threats,
#: whose listing usually means a compromised or hijacked site, and ``reaffected``,
#: domains UT1 knows to have changed owner.
UT1_DISQUALIFYING: tuple[str, ...] = (
    "cryptojacking",
    "ddos",
    "malware",
    "phishing",
    "reaffected",
    "stalkerware",
)


def _read_domains(path: Path) -> set[str]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return {
            d for line in fh if (d := line.strip().lower()) and not d.startswith("#")
        }


def load_disqualified(root: Path) -> set[str]:
    """Domains in any of :data:`UT1_DISQUALIFYING`.

    Args:
        root: The ``blacklists`` directory from the UT1 tarball.

    Returns:
        set[str]: The domains to exclude.
    """
    out: set[str] = set()
    for category in UT1_DISQUALIFYING:
        out |= _read_domains(root / category / "domains")
    return out


def load_reviewed(path: Path) -> set[str]:
    """Domains a human review found the UT1 label stale for.

    The file (``tests/eval/ut1_reviewed.csv``) records what each site was on the
    date it was checked, and the rule the review followed.

    Args:
        path: CSV with a ``domain`` column; ``#`` lines are comments.

    Returns:
        set[str]: The domains to exclude.
    """
    with open(path, encoding="utf-8") as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        return {d for row in rows if (d := (row.get("domain") or "").strip().lower())}


def load_train_domains(path: Path) -> set[str]:
    """Training-split domains of the corpus, from ``screenshot-index.tab``.

    Args:
        path: The ``index,full_domain`` corpus index.

    Returns:
        set[str]: Corpus domains in the training split.
    """
    with open(path, encoding="utf-8") as fh:
        return {
            d
            for row in csv.DictReader(fh)
            if (d := row["full_domain"].strip().lower()) and not is_held_out(d)
        }


def related_to_training(
    domain: str, train: AbstractSet[str], train_parents: AbstractSet[str]
) -> bool:
    """Whether ``domain`` is a parent or subdomain of a training-split domain.

    Args:
        domain: Candidate evaluation domain.
        train: Training-split corpus domains.
        train_parents: Every proper parent suffix of a domain in ``train``.

    Returns:
        bool: True if the model has seen the same site under another name.
    """
    if domain in train_parents:
        return True
    labels = domain.split(".")
    return any(".".join(labels[i:]) in train for i in range(1, len(labels) - 1))


def parents_of(domains: AbstractSet[str]) -> set[str]:
    """Every proper parent suffix (two labels or more) of each domain.

    Args:
        domains: Domain names.

    Returns:
        set[str]: ``a.b.c.com`` contributes ``b.c.com`` and ``c.com``.
    """
    out: set[str] = set()
    for domain in domains:
        labels = domain.split(".")
        out.update(".".join(labels[i:]) for i in range(1, len(labels) - 1))
    return out


def load_ut1(root: Path) -> dict[str, set[str]]:
    """Map each listed domain to the piedomains classes UT1 implies for it.

    Args:
        root: The ``blacklists`` directory from the UT1 tarball.

    Returns:
        dict[str, set[str]]: Domain to mapped classes. A mapped category with no
        ``domains`` file raises :class:`FileNotFoundError` from ``open``.
    """
    labels: dict[str, set[str]] = defaultdict(set)
    for category, ours in UT1_TO_OURS.items():
        for domain in _read_domains(root / category / "domains"):
            labels[domain].add(ours)
    return labels


def load_tranco(path: Path) -> dict[str, int]:
    """Read a Tranco ``rank,domain`` CSV.

    Args:
        path: The Tranco list.

    Returns:
        dict[str, int]: Domain to rank.
    """
    with open(path, encoding="utf-8") as fh:
        return {row[1].strip().lower(): int(row[0]) for row in csv.reader(fh) if row}


def build(
    ut1: dict[str, set[str]],
    tranco: dict[str, int],
    per_class: int,
    disqualified: AbstractSet[str] = frozenset(),
    train: AbstractSet[str] = frozenset(),
    reviewed: AbstractSet[str] = frozenset(),
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Select the evaluation rows.

    A reviewed domain is dropped before the per-class cap, so a rebuild fills its
    place with the next domain in hash order rather than leaving the class short.

    Args:
        ut1: Output of :func:`load_ut1`.
        tranco: Output of :func:`load_tranco`.
        per_class: Most domains to keep for one class.
        disqualified: Output of :func:`load_disqualified`.
        train: Output of :func:`load_train_domains`.
        reviewed: Output of :func:`load_reviewed`.

    Returns:
        tuple: The rows, and counts of why candidates were dropped.
    """
    train_parents = parents_of(train)
    dropped = {
        "ambiguous": 0,
        "disqualified": 0,
        "reviewed": 0,
        "train_split": 0,
        "train_site": 0,
    }
    by_class: dict[str, list[str]] = defaultdict(list)
    for domain in tranco:
        classes = ut1.get(domain)
        if not classes:
            continue
        if len(classes) > 1:
            dropped["ambiguous"] += 1
            continue
        if domain in disqualified:
            dropped["disqualified"] += 1
            continue
        if domain in reviewed:
            dropped["reviewed"] += 1
            continue
        if not is_held_out(domain):
            dropped["train_split"] += 1
            continue
        if related_to_training(domain, train, train_parents):
            dropped["train_site"] += 1
            continue
        by_class[next(iter(classes))].append(domain)

    def order(domain: str) -> bytes:
        return hashlib.sha256(domain.encode("utf-8")).digest()

    rows: list[dict[str, object]] = []
    for label in sorted(by_class):
        for domain in sorted(by_class[label], key=order)[:per_class]:
            rows.append(
                {"domain": domain, "expected": label, "tranco_rank": tranco[domain]}
            )
    return rows, dropped


def main(argv: list[str] | None = None) -> int:
    """Write the evaluation CSV.

    Args:
        argv: Argument list. Defaults to ``sys.argv[1:]``.

    Returns:
        int: Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Build an evaluation set of popular domains labeled by UT1"
    )
    parser.add_argument(
        "--ut1", type=Path, required=True, help="UT1 blacklists directory"
    )
    parser.add_argument(
        "--tranco", type=Path, required=True, help="Tranco rank,domain CSV"
    )
    parser.add_argument("--tranco-id", required=True, help="Tranco list ID, recorded")
    parser.add_argument("--ut1-date", required=True, help="UT1 download date, recorded")
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="screenshot-index.tab, to exclude sites the model trained on",
    )
    parser.add_argument(
        "--reviewed",
        type=Path,
        help="ut1_reviewed.csv: domains whose UT1 label a review found stale",
    )
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rows, dropped = build(
        load_ut1(args.ut1),
        load_tranco(args.tranco),
        args.per_class,
        disqualified=load_disqualified(args.ut1),
        train=load_train_domains(args.corpus),
        reviewed=load_reviewed(args.reviewed) if args.reviewed else frozenset(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        fh.write(
            "# Popular domains labeled by UT1, built by training/build_ut1_eval.py.\n"
            "# UT1 by Fabrice Prigent, Universite Toulouse Capitole, CC BY-SA 4.0:\n"
            "# https://dsi.ut-capitole.fr/blacklists/ -- categories mapped to piedomains\n"
            "# classes, intersected with Tranco, and filtered; see the builder.\n"
            f"# Tranco list {args.tranco_id}; UT1 downloaded {args.ut1_date}.\n"
            "# Held-out split only; read that module's docstring before trusting a score.\n"
        )
        if args.reviewed:
            fh.write(
                f"# Rows listed in {args.reviewed.name} are excluded (UT1 label "
                "stale); see that file.\n"
            )
        writer = csv.DictWriter(
            fh, fieldnames=["domain", "expected", "tranco_rank"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row["expected"])] += 1
    sys.stderr.write(f"{len(rows)} rows; dropped {dropped}\n")
    for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        sys.stderr.write(f"  {label:16s} {n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
