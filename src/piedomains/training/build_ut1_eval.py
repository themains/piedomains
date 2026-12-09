#!/usr/bin/env python3
r"""Build an evaluation set of popular domains labeled by UT1.

**Why this exists.** ``tests/eval/labels.csv`` is a few dozen domains labeled by hand,
too few to say whether a change helps any one class. UT-Capitole's blacklists (UT1) are
the maintained successor to Shallalist and label millions of domains; crossed with the
Tranco top million they give thousands of *popular* domains with a label this project did
not produce.

**What keeps it honest.**

* Only domains outside the training split (:func:`splits.is_held_out`) are kept, so no
  domain the model trained on can be scored.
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

Usage::

    uv run python -m piedomains.training.build_ut1_eval \\
        --ut1 data/ut1/blacklists --tranco data/tranco-GQ5JK.csv --tranco-id GQ5JK \\
        --per-class 200 --out tests/eval/ut1_tranco.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from .splits import is_held_out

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
        with open(
            root / category / "domains", encoding="utf-8", errors="replace"
        ) as fh:
            for line in fh:
                domain = line.strip().lower()
                if domain and not domain.startswith("#"):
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
    ut1: dict[str, set[str]], tranco: dict[str, int], per_class: int
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Select the evaluation rows.

    Args:
        ut1: Output of :func:`load_ut1`.
        tranco: Output of :func:`load_tranco`.
        per_class: Most domains to keep for one class.

    Returns:
        tuple: The rows, and counts of why candidates were dropped.
    """
    dropped = {"ambiguous": 0, "train_split": 0}
    by_class: dict[str, list[str]] = defaultdict(list)
    for domain in tranco:
        classes = ut1.get(domain)
        if not classes:
            continue
        if len(classes) > 1:
            dropped["ambiguous"] += 1
            continue
        if not is_held_out(domain):
            dropped["train_split"] += 1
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
    parser.add_argument("--per-class", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rows, dropped = build(load_ut1(args.ut1), load_tranco(args.tranco), args.per_class)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        fh.write(
            "# Popular domains labeled by UT1, built by training/build_ut1_eval.py.\n"
            f"# Tranco list {args.tranco_id}; UT1 downloaded {args.ut1_date}.\n"
            "# Held-out split only; read that module's docstring before trusting a score.\n"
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
