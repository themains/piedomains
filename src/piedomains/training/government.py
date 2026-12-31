"""Fit a binary government text model from labeled, split JSON lines."""

import argparse
import csv
import gzip
import json
import lzma
import math
from pathlib import Path

import numpy as np

from piedomains.classify.government import WORD_PATTERN, _score, clean_text


def _read_rows(path: Path) -> list[dict]:
    # Unicode line separators may occur inside a JSON string.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def main() -> None:
    """Train, set a validation cutoff and verify portable scores before export."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", choices=("us", "international"), default="us")
    args = parser.parse_args()
    rows = _read_rows(args.input)
    docs = [clean_text(r["text"], model=args.model) for r in rows]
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
    international = args.model == "international"
    if international:
        # Character fragments share word stems and work without space-delimited words.
        vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 4),
            min_df=3,
            sublinear_tf=True,
            max_features=40000,
        )
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, sublinear_tf=True, token_pattern=WORD_PATTERN
        )
    vectorizer.fit([doc for doc, use in zip(docs, train, strict=True) if use])
    x = vectorizer.transform(docs)
    model = LogisticRegression(
        C=4, class_weight="balanced", solver="liblinear", random_state=17
    )
    weights = None
    if international:
        # Balance the two labels within each country even when retrieval rates differ.
        countries = np.asarray([row["country"] for row in rows])[train]
        weights = np.ones(len(countries))
        for country in set(countries):
            for label in (0, 1):
                selected = (countries == country) & (labels[train] == label)
                if not selected.any():
                    raise ValueError(f"Missing training class in {country}")
                weights[selected] = (countries == country).sum() / (2 * selected.sum())
        model.set_params(class_weight=None)
    model.fit(x[train], labels[train], sample_weight=weights)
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
    if international:
        params["analyzer"] = "char"
    predictions = []
    for i, (row, text, margin) in enumerate(zip(rows, docs, scores, strict=True)):
        portable = _score(text, params)
        if portable is None:
            if x[i].nnz:
                raise ValueError(f"Missing features for {row['host']}")
            result = {"margin": None, "threshold": threshold, "flag": None}
        else:
            if not math.isclose(portable["margin"], float(margin), abs_tol=1e-10):
                raise ValueError(f"Check export for {row['host']}")
            result = dict(portable)
        predictions.append(
            {key: row[key] for key in ("host", "split", "label")} | result
        )
    with args.predictions.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    payload = json.dumps(params, sort_keys=True, allow_nan=False).encode()
    args.output.write_bytes(
        lzma.compress(payload) if international else gzip.compress(payload, mtime=0)
    )


if __name__ == "__main__":
    main()
