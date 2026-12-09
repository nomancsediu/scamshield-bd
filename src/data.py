"""Map raw CSVs in data/raw/ to a common (text, label) schema.

Input:  data/raw/bttc.csv, data/raw/banglabarta.csv
Output: data/processed/bttc.csv, data/processed/banglabarta.csv
Labels are normalized to Scam, Promotional and Normal.

Only column/label renaming happens here. Cleaning, deduplication
and splitting are later preprocessing steps.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

BTTC_LABELS = {
    "HAM": "Normal",
    "PROMO": "Promotional",
    "SPAM": "Scam",
}

BANGLABARTA_LABELS = {
    "smish": "Scam",
    "promo": "Promotional",
    "normal": "Normal",
}


def load_csv(
    path: Path,
    text_col: str,
    label_col: str,
    labels: dict[str, str],
) -> pd.DataFrame:
    """Read one raw CSV and return only `text,label` rows."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw file: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    missing = [col for col in (text_col, label_col) if col not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}; "
            f"found {list(df.columns)}"
        )

    out = df.loc[:, [text_col, label_col]].copy()
    out.columns = ["text", "label"]
    out["label"] = out["label"].astype(str).str.strip()

    unknown = sorted(set(out["label"]) - set(labels))
    if unknown:
        raise ValueError(f"{path.name}: unknown labels {unknown}")

    out["label"] = out["label"].map(labels)
    return out.reset_index(drop=True)


def load_bttc() -> pd.DataFrame:
    """BTTC columns: Text, Text_Clean, Label, Source, Annotation_Process."""
    return load_csv(RAW_DIR / "bttc.csv", "Text", "Label", BTTC_LABELS)


def load_banglabarta() -> pd.DataFrame:
    """BanglaBarta columns: label, text."""
    return load_csv(
        RAW_DIR / "banglabarta.csv", "text", "label", BANGLABARTA_LABELS
    )


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    datasets = {
        "bttc": load_bttc(),
        "banglabarta": load_banglabarta(),
    }

    for name, df in datasets.items():
        path = PROCESSED_DIR / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"{name}: {len(df)} rows -> {path}")
        print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
