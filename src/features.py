"""One sklearn Pipeline: raw text -> TF-IDF + handmade features.

Pipeline branches:
  word:     normalize -> TF-IDF (word 1-2 grams)
  char:     normalize -> TF-IDF (char 2-5 grams)
  handmade: raw text -> 5 number -> MinMaxScaler

Important:
- Word TF-IDF uses a whitespace token pattern. The sklearn default
  token pattern breaks Bangla words at vowel signs.
- Handmade features are taken from RAW text (before placeholders),
  so link/phone/amount can still be detected. Bangla digits are
  converted first so patterns match Bangla-digit numbers too.
- Word/char TF-IDF are >= 0 and handmade features are scaled to
  [0, 1], so the full pipeline output has no negative values.
  That keeps it safe for Naive Bayes.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

try:  # package hishebe import (from src.features import ...)
    from .preprocess import (
        AMOUNT_RE,
        PHONE_RE,
        URL_RE,
        TextNormalizer,
        to_english_digits,
    )
except ImportError:  # script hishebe chalale (python src/features.py)
    from preprocess import (
        AMOUNT_RE,
        PHONE_RE,
        URL_RE,
        TextNormalizer,
        to_english_digits,
    )


class HandmadeFeatures(BaseEstimator, TransformerMixin):
    """Raw text theke 5 ta number banay.

    Columns: length, digit_ratio, has_link, has_phone, has_amount
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw_text in X:
            text = str(raw_text)
            # Bangla digit thakle age English digit banai, jate
            # phone/amount pattern match kore.
            check_text = to_english_digits(text)

            digit_count = sum(ch.isdigit() for ch in text)
            rows.append(
                [
                    len(text),
                    digit_count / max(len(text), 1),
                    int(bool(URL_RE.search(check_text))),
                    int(bool(PHONE_RE.search(check_text))),
                    int(bool(AMOUNT_RE.search(check_text))),
                ]
            )
        return np.array(rows, dtype=float)


def build_pipeline(max_features: int | None = None) -> Pipeline:
    """Raw Bangla text nebe, number er matrix dibe. Ekta Pipeline.

    max_features dile word ar char TF-IDF duitar-i sobcheye beshi
    guruttopurno (frequency) word/char-feature rakha hoy. Speed er
    jonno train.py te eta use kora hoy.
    """
    word_branch = Pipeline(
        [
            ("normalize", TextNormalizer()),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    token_pattern=r"\S+",
                    max_features=max_features,
                ),
            ),
        ]
    )

    char_branch = Pipeline(
        [
            ("normalize", TextNormalizer()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    max_features=max_features,
                ),
            ),
        ]
    )

    handmade_branch = Pipeline(
        [
            ("extract", HandmadeFeatures()),
            ("scale", MinMaxScaler()),
        ]
    )

    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", word_branch),
                        ("char", char_branch),
                        ("handmade", handmade_branch),
                    ]
                ),
            )
        ]
    )
