# Data sources and licences

> TODO (team member ra fill koren): source URL, licence ar citation
> ekhane bhoren. Agent licence andaj kore likhbe na.

## 1. BTTC — Bangla Tri-class Text Corpus

- **Raw file (local):** `data/raw/bttc.csv` (extracted from
  `data/raw/BTTC - A Bangla Tri-class Text Corpus for Spam, Ha.zip`)
- **Source URL:** TODO — fill koren (Mendeley Data page)
- **DOI / citation:** TODO — fill koren
- **Licence:** TODO — fill koren (zip er vitore `Readme.txt` ache, sekhan theke dekhe confirm kore likhen)
- **Local file er vitore ja paoa geche (inspect kore):**
  - Zip er moddhe: `BTTC.csv`, `Readme.txt`
  - Columns: `Text`, `Text_Clean`, `Label`, `Source`, `Annotation_Process`
  - Label values: `HAM` (3,904), `PROMO` (3,695), `SPAM` (2,684) — mot 10,283 rows
  - Readme onujayi author: Labib Tahmid, Istiak Abedin, Kawsar Ahmed,
    Zinedin Hassan Chowdhury, Babe Sultana (Green University of Bangladesh)
- **Amader kaj e byabohar:** training / validation / testing (main dataset)
- **Processed output:** `data/processed/bttc.csv` — columns `text,label`;
  mapping `HAM -> Normal`, `PROMO -> Promotional`, `SPAM -> Scam`

## 2. BanglaBarta

- **Raw file (local):** `data/raw/banglabarta.csv` (extracted from
  `data/raw/Bangalabarta  A Spam  Smishing SMS Dataset Bangla.zip`;
  zip er moddhe arekta zip, tar moddhe CSV chilo)
- **Source URL:** TODO — fill koren (Mendeley Data page)
- **DOI / citation:** TODO — fill koren
- **Licence:** TODO — fill koren (ei zip e alada Readme/licence file paoa jay nai)
- **Local file er vitore ja paoa geche (inspect kore):**
  - Inner CSV: `BangalaBarta bangla_spam_sms smishing.csv`
  - Columns: `label`, `text`
  - Label values: `smish` (924), `promo` (924), `normal` (924) — mot 2,772 rows
- **Amader kaj e byabohar:** shudhu final cross-dataset test — training,
  validation, tuning ba model selection e kokhono na (AGENTS.md rule 4)
- **Processed output:** `data/processed/banglabarta.csv` — columns `text,label`;
  mapping `smish -> Scam`, `promo -> Promotional`, `normal -> Normal`
