"""Load raw BTTC and BanglaBarta CSVs from data/raw/ and map both to a
common (text, label) schema with labels: Scam, Promotional, Normal.

Raw CSVs in data/raw/ (extracted from the downloaded zips, kept there):
  data/raw/bttc.csv         <- BTTC.csv inside the BTTC zip
  data/raw/banglabarta.csv  <- csv inside the nested zip inside the
                               BanglaBarta zip

Column / label names below were taken from the actual files inspected
in data/raw/ (no guessing). If a future file layout differs, this
module raises instead of silently guessing column names.

  BTTC (data/raw/bttc.csv)
    columns: Text, Text_Clean, Label, Source, Annotation_Process
    Label values: HAM (3904), PROMO (3695), SPAM (2684)  [10,283 rows]
    Mapping: HAM -> Normal, PROMO -> Promotional, SPAM -> Scam
    Text column used: "Text" (raw). "Text_Clean" is left for the
    preprocessing step, so no cleaning happens here.

  BanglaBarta (data/raw/banglabarta.csv)
    columns: label, text
    label values: smish (924), promo (924), normal (924)  [2,772 rows]
    Mapping: smish -> Scam, promo -> Promotional, normal -> Normal

Outputs are saved separately (never merged, never used for training
here):
  data/processed/bttc.csv
  data/processed/banglabarta.csv

This module only renames/maps columns and labels. Duplicate removal,
normalization, placeholders and splitting are later preprocessing
steps (see AGENTS.md) and are intentionally not done here.

Run:  .venv/bin/python src/data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

BTTC_CSV = RAW_DIR / "bttc.csv"
BANGLABARTA_CSV = RAW_DIR / "banglabarta.csv"

COMMON_LABELS = {"Scam", "Promotional", "Normal"}

# Actual label values observed in the inspected files (keys are the
# stripped, case-folded source values).
BTTC_LABEL_MAP = {
    "ham": "Normal",
    "promo": "Promotional",
    "spam": "Scam",
}

BANGLABARTA_LABEL_MAP = {
    "smish": "Scam",  # Smishing -> Scam (per proposal / task)
    "promo": "Promotional",
    "normal": "Normal",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw CSV not found: {path}. "
            f"Extract it from the zip in data/raw/ first "
            f"(expected file: {path.name})."
        )
    return pd.read_csv(path, encoding="utf-8-sig")


def _require_columns(df: pd.DataFrame, expected: list[str], source: str) -> None:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"{source}: missing expected columns {missing}. "
            f"Actual columns: {list(df.columns)}"
        )


def map_to_text_label(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    label_map: dict[str, str],
    source: str,
) -> pd.DataFrame:
    """Select (text_col, label_col), rename, and map labels.

    Unknown source labels raise ValueError (no guessing / dropping).
    Row order is preserved; no rows are dropped here.
    """
    _require_columns(df, [text_col, label_col], source)

    out = df[[text_col, label_col]].copy()
    out.columns = ["text", "label"]

    keys = out["label"].astype(str).str.strip().str.casefold()
    unknown = sorted(set(keys) - set(label_map))
    if unknown:
        raise ValueError(
            f"{source}: unknown label value(s) {unknown}. "
            f"Known mapping keys: {sorted(label_map)}"
        )
    out["label"] = keys.map(label_map)

    assert set(out["label"]) <= COMMON_LABELS
    return out.reset_index(drop=True)


def load_bttc(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """BTTC: data/raw/bttc.csv, columns Text/Text_Clean/Label/Source/..."""
    df = _read_csv(raw_dir / BTTC_CSV.name)
    return map_to_text_label(df, "Text", "Label", BTTC_LABEL_MAP, "BTTC")


def load_banglabarta(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """BanglaBarta: data/raw/banglabarta.csv, columns label/text."""
    df = _read_csv(raw_dir / BANGLABARTA_CSV.name)
    return map_to_text_label(
        df, "text", "label", BANGLABARTA_LABEL_MAP, "BanglaBarta"
    )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    bttc = load_bttc()
    banglabarta = load_banglabarta()

    bttc_path = PROCESSED_DIR / "bttc.csv"
    banglabarta_path = PROCESSED_DIR / "banglabarta.csv"
    bttc.to_csv(bttc_path, index=False, encoding="utf-8")
    banglabarta.to_csv(banglabarta_path, index=False, encoding="utf-8")

    for name, frame, path in [
        ("BTTC", bttc, bttc_path),
        ("BanglaBarta", banglabarta, banglabarta_path),
    ]:
        print(f"{name}: {len(frame)} rows -> {path}")
        print(frame["label"].value_counts().to_string())
        print()


if __name__ == "__main__":
    main()
