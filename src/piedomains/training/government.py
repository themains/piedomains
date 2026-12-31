"""Fit a binary government text model from labeled, split JSON lines."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from piedomains.classify.government import WORD_PATTERN, _score, clean_text


def main() -> None:
    """Train, set a validation cutoff and verify portable scores before export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    docs = [clean_text(r["text"]) for r in rows]
    if (
        not all(docs)
        or len(set(docs)) != len(rows)
        or len({r["host"] for r in rows}) != len(rows)
    ):
        raise ValueError("Supply usable pages with distinct hosts and cleaned texts")
    labels = np.array([r["label"] for r in rows])
    splits = np.array([r["split"] for r in rows])
    if set(labels) != {0, 1} or set(splits) != {"train", "validation", "test"}:
        raise ValueError("Expected binary labels and train, validation and test splits")
    train = splits == "train"
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=WORD_PATTERN
    )
    vectorizer.fit([doc for doc, use in zip(docs, train, strict=True) if use])
    x = vectorizer.transform(docs)
    model = LogisticRegression(
        C=4, class_weight="balanced", solver="liblinear", random_state=17
    )
    model.fit(x[train], labels[train])
    scores = model.decision_function(x)
    controls = np.sort(scores[(splits == "validation") & (labels == 0)])[::-1]
    if not len(controls):
        raise ValueError("Need validation comparison pages")
    # Permit at most 5% of validation controls to enter the review queue.
    threshold = float(controls[len(controls) // 20]) + 1e-10
    params = {
        "intercept": float(np.asarray(model.intercept_).item()),
        "threshold": threshold,
        "features": {
            word: [float(idf), float(weight)]
            for word, idf, weight in zip(
                vectorizer.get_feature_names_out(),
                vectorizer.idf_,
                model.coef_[0],
                strict=True,
            )
        },
    }
    predictions = []
    for row, text, margin in zip(rows, docs, scores, strict=True):
        portable = _score(text, params)
        if portable is None or not math.isclose(
            portable["margin"], float(margin), abs_tol=1e-10
        ):
            raise ValueError(f"Check export for {row['host']}")
        predictions.append(
            {
                "host": row["host"],
                "split": row["split"],
                "label": row["label"],
                **portable,
            }
        )
    with args.predictions.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    args.output.write_bytes(
        gzip.compress(
            json.dumps(params, sort_keys=True, allow_nan=False).encode(), mtime=0
        )
    )


if __name__ == "__main__":
    main()
