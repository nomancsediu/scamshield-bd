"""Text normalization, cleaning and train/validation/test split.

Input:  data/raw/bttc.csv, data/raw/banglabarta.csv (via src.data)
Output: data/processed/bttc_train.csv
        data/processed/bttc_validation.csv
        data/processed/bttc_test.csv
        data/processed/banglabarta_test.csv (overlap with BTTC removed)
        reports/banglabarta_overlap.md

Normalization (normalize_text):
  1. Unicode NFC + remove zero-width characters
  2. Bangla digits (০-৯) -> English digits (0-9)
  3. URL -> <URL>, phone -> <PHONE>, OTP code -> <OTP>, money -> <AMOUNT>
  4. Extra spaces/newlines -> single space

Empty rows and duplicates are removed AFTER normalization, and
before splitting.
"""

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split

try:  # package hishebe import (from src.preprocess import ...)
    from .data import load_banglabarta, load_bttc
except ImportError:  # script hishebe chalale (python src/preprocess.py)
    from data import load_banglabarta, load_bttc

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "banglabarta_overlap.md"

# --- Patterns (digit conversion er pore kaj kore, tai English digit) ---

URL_RE = re.compile(
    r"https?://\S+|www\.\S+"
    r"|\b[\w-]+\.(?:com|net|org|ly|me|bd|info|xyz|site|top|click|live|online)(?:/\S*)?"
)

PHONE_RE = re.compile(r"(?:(?:\+880|880|0)1[3-9][0-9Xx]{8}|\d{4,6}X{4,6})\b")

OTP_RE = re.compile(
    r"((?:otp|pin|code|ওটিপি|পিন|কোড)"
    r"\s*(?:(?:is|holo|hoilo|হচ্ছে|হলো|নম্বর)\s*)?[:=\-]?\s*)\d{4,6}\b",
    re.IGNORECASE,
)

AMOUNT_RE = re.compile(
    # টাকায় / টাকাতে er moto sesher ongsho shoho dhora hoy
    r"(?:\d[\d,]*\s*(?:৳|টাকা(?:য়|তে)?|tk\b)|৳\s*\d[\d,]*|tk\s*\d[\d,]*)",
    re.IGNORECASE,
)

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def to_english_digits(text: str) -> str:
    """Bangla digit (০-৯) gula English digit (0-9) banay."""
    return str(text).translate(_BANGLA_DIGITS)


def normalize_text(text) -> str:
    """Ekta message normalize kore: Unicode, digit, placeholder, space."""
    if text is None:
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u200c", "").replace("\u200d", "")
    text = to_english_digits(text)

    text = URL_RE.sub(" <URL> ", text)
    text = PHONE_RE.sub(" <PHONE> ", text)
    text = OTP_RE.sub(r"\1 <OTP>", text)
    text = AMOUNT_RE.sub(" <AMOUNT> ", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


class TextNormalizer(BaseEstimator, TransformerMixin):
    """Pipeline er jonno: raw text list -> normalized text list."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([normalize_text(text) for text in X], dtype=object)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize kore empty row ar duplicate bad dey. Salt: text,label."""
    cleaned = df.copy()
    cleaned["text"] = (
        cleaned["text"].fillna("").astype(str).apply(normalize_text)
    )
    cleaned = cleaned[cleaned["text"] != ""]
    cleaned = cleaned.drop_duplicates(subset=["text"], keep="first")
    return cleaned[["text", "label"]].reset_index(drop=True)


def remove_overlap(
    bttc_texts: set[str], external_df: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """BTTC te ache emon BanglaBarta message external theke bad dey."""
    overlap = set(bttc_texts) & set(external_df["text"])
    kept = external_df[~external_df["text"].isin(overlap)]
    return kept.reset_index(drop=True), sorted(overlap)


def split_dataset(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """BTTC ke 70/15/15 split kore, class ratio thik rekhe (stratified)."""
    train, rest = train_test_split(
        df,
        train_size=0.70,
        stratify=df["label"],
        random_state=random_state,
    )
    validation, test = train_test_split(
        rest,
        train_size=0.50,
        stratify=rest["label"],
        random_state=random_state,
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def write_overlap_report(overlap_texts: list[str], path: Path = REPORT_PATH) -> None:
    lines = [
        "# BanglaBarta overlap with BTTC",
        "",
        f"- Overlapping messages: {len(overlap_texts)}",
        "- Egulo BanglaBarta theke bad deya hoyeche "
        "(`data/processed/banglabarta_test.csv`).",
        "",
    ]
    if overlap_texts:
        lines.append("## Overlapping messages (normalized text)")
        lines.append("")
        lines.extend(f"- {text}" for text in overlap_texts)
    else:
        lines.append("Kono overlap paoa jay nai.")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    bttc_raw = load_bttc()
    external_raw = load_banglabarta()

    bttc = clean_dataset(bttc_raw)
    external = clean_dataset(external_raw)
    print(f"BTTC: {len(bttc_raw)} raw -> {len(bttc)} clean")
    print(f"BanglaBarta: {len(external_raw)} raw -> {len(external)} clean")

    external_clean, overlap = remove_overlap(set(bttc["text"]), external)
    print(f"Overlap with BTTC removed from BanglaBarta: {len(overlap)}")
    print(f"BanglaBarta external test rows: {len(external_clean)}")
    write_overlap_report(overlap)

    train, validation, test = split_dataset(bttc)
    train.to_csv(PROCESSED_DIR / "bttc_train.csv", index=False, encoding="utf-8")
    validation.to_csv(
        PROCESSED_DIR / "bttc_validation.csv", index=False, encoding="utf-8"
    )
    test.to_csv(PROCESSED_DIR / "bttc_test.csv", index=False, encoding="utf-8")
    external_clean.to_csv(
        PROCESSED_DIR / "banglabarta_test.csv", index=False, encoding="utf-8"
    )

    for name, part in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        print(f"\n{name}: {len(part)} rows")
        print(part["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
