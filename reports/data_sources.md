# Data sources and licences

> TODO: source URL, DOI/citation ar licence team member ra fill koren.
> Licence andaj kore likha jabe na.

## 1. BTTC — Bangla Tri-class Text Corpus

- **Raw file:** `data/raw/bttc.csv`
- **Source URL:** TODO
- **DOI / citation:** TODO
- **Licence:** TODO (details: `data/raw/BTTC_Readme.txt`)
- **Columns:** `Text`, `Text_Clean`, `Label`, `Source`, `Annotation_Process`
- **Labels:** `HAM` (3,904), `PROMO` (3,695), `SPAM` (2,684) — 10,283 rows
- **Author (readme onujayi):** Labib Tahmid, Istiak Abedin, Kawsar Ahmed,
  Zinedin Hassan Chowdhury, Babe Sultana (Green University of Bangladesh)
- **Use:** training / validation / testing
- **Processed:** `data/processed/bttc.csv` (`text,label`);
  `HAM -> Normal`, `PROMO -> Promotional`, `SPAM -> Scam`

## 2. BanglaBarta

- **Raw file:** `data/raw/banglabarta.csv`
- **Source URL:** TODO
- **DOI / citation:** TODO
- **Licence:** TODO
- **Columns:** `label`, `text`
- **Labels:** `smish` (924), `promo` (924), `normal` (924) — 2,772 rows
- **Use:** only final cross-dataset test (AGENTS.md rule 4)
- **Processed:** `data/processed/banglabarta.csv` (`text,label`);
  `smish -> Scam`, `promo -> Promotional`, `normal -> Normal`
