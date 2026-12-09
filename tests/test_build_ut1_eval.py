#!/usr/bin/env python

"""Tests for the UT1 x Tranco evaluation-set builder.

The set is only worth having if no training-split domain can enter it, a domain UT1
files under two disagreeing classes is dropped rather than guessed, and the selection is
the same on every run.
"""

import tempfile
import unittest
from pathlib import Path

from piedomains.constants import classes
from piedomains.training.build_ut1_eval import UT1_TO_OURS, build, load_ut1, main
from piedomains.training.splits import split_of


def domains_in(split, n, prefix="d"):
    """Return ``n`` synthetic domains that hash into ``split``."""
    found, i = [], 0
    while len(found) < n:
        name = f"{prefix}{i}.com"
        if split_of(name) == split:
            found.append(name)
        i += 1
    return found


class TestBuild(unittest.TestCase):
    def test_mapping_targets_are_runtime_classes(self):
        """A label evaluate.py rejects would fail the whole run, so catch it here."""
        self.assertLessEqual(set(UT1_TO_OURS.values()), set(classes))

    def test_training_split_domains_never_enter(self):
        train = domains_in("train", 5, "t")
        held = domains_in("test", 3, "h") + domains_in("val", 2, "v")
        ut1 = {d: {"news"} for d in train + held}
        tranco = {d: r for r, d in enumerate(train + held, 1)}
        rows, dropped = build(ut1, tranco, per_class=100)
        self.assertEqual({r["domain"] for r in rows}, set(held))
        self.assertEqual(dropped["train_split"], 5)

    def test_disagreeing_labels_are_dropped(self):
        held = domains_in("test", 2, "h")
        ut1 = {held[0]: {"news", "shopping"}, held[1]: {"news"}}
        rows, dropped = build(ut1, {held[0]: 1, held[1]: 2}, per_class=100)
        self.assertEqual([r["domain"] for r in rows], [held[1]])
        self.assertEqual(dropped["ambiguous"], 1)

    def test_cap_and_order_do_not_depend_on_input_order(self):
        held = domains_in("test", 10, "h")
        ut1 = {d: {"games"} for d in held}
        forward = build(ut1, {d: r for r, d in enumerate(held, 1)}, per_class=4)[0]
        backward = build(
            ut1, {d: r for r, d in enumerate(reversed(held), 1)}, per_class=4
        )[0]
        self.assertEqual(len(forward), 4)
        self.assertEqual(
            [r["domain"] for r in forward], [r["domain"] for r in backward]
        )

    def test_end_to_end_csv_loads_in_evaluate(self):
        from piedomains.training.evaluate import load_labels

        held = domains_in("test", 3, "h")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "blacklists"
            for category in UT1_TO_OURS:
                (root / category).mkdir(parents=True)
                (root / category / "domains").write_text("")
            (root / "press" / "domains").write_text("\n".join(held) + "\n")
            (root / "porn" / "domains").write_text(held[0] + "\n")
            tranco = Path(tmp) / "tranco.csv"
            tranco.write_text("".join(f"{i},{d}\n" for i, d in enumerate(held, 1)))
            out = Path(tmp) / "eval.csv"
            self.assertEqual(len(load_ut1(root)[held[0]]), 2)
            code = main(
                [
                    "--ut1", str(root), "--tranco", str(tranco), "--tranco-id", "X",
                    "--ut1-date", "2026-01-01", "--out", str(out),
                ]
            )  # fmt: skip
            self.assertEqual(code, 0)
            labels = load_labels(out)
        self.assertEqual(sorted(r["domain"] for r in labels), sorted(held[1:]))
        self.assertTrue(all(r["expected"] == "news" for r in labels))


if __name__ == "__main__":
    unittest.main()
