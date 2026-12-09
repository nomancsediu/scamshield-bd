# AGENTS.md — ScamShield BD

Rules for anyone (human or AI agent) working in this repository.

## Project in short

ScamShield BD is an explainable ML system to classify Bangla SMS
(per README.md) into three classes:

- **Scam** — fake bonus / money-sent-by-mistake / PIN-OTP requests
- **Promotional** — real telecom/commercial offers
- **Normal** — everyday messages

It should also show *why*: the words that pushed the model towards
its decision (planned: LIME / SHAP). Planned app endpoints:
`/api/predict`, `/api/explain` (FastAPI).

- **BTTC (Bangla Tri-class Text Corpus)** — training, validation and testing.
- **BanglaBarta** — cross-dataset test only (see rules below).

## Proposal plan (ScamShield BD proposal, Dec 3 2026, CSE431 Fall 2026)

- App e user SMS paste korbe; output: predicted class, confidence,
  highlighted important words, ar scam hole short safety tip.
- Datasets (Mendeley Data, common labels Scam/Promotional/Normal):
  - BTTC: 10,283 messages — Normal 3,904, Promotional 3,695, Scam 2,684.
    Main dataset: training, validation, testing.
  - BanglaBarta: 2,772 SMS — Smishing (→ Scam), Promotional, Normal.
    Shudhu final cross-dataset test, never training.
- Methodology (7 step): data collection/labelling → EDA →
  preprocessing/feature engineering → model development →
  tuning/evaluation → explainability (LIME/SHAP) → FastAPI app.
- Preprocessing: empty row-duplicate remove (split er age), Bangla
  text normalize (Unicode, digits, extra spaces), phone/link/money/
  OTP → placeholder (`<PHONE>`, `<URL>`, etc.), TF-IDF words (1–2g)
  + chars (2–5g), handmade features (length, digit ratio, has_link,
  has_phone, has_amount; scaled), split 70/15/15 stratified.
- Models (9): Logistic Regression, Linear SVM, Multinomial NB,
  Complement NB, KNN, Decision Tree, Random Forest, LightGBM,
  MLP — same pipeline, 5-fold stratified CV.
- Tuning: at least Linear SVM, Logistic Regression, LightGBM with
  RandomizedSearchCV; metrics: precision, recall, F1, macro F1,
  ROC-AUC, confusion matrix (scam koto miss hocche, seta focus).
- Save final pipeline with joblib; serve via FastAPI
  `/api/predict`, `/api/explain`.
- Target (goal, result na): scam recall ≥ 0.90. Final report e
  shudhu actual experiment er number jabe.

## Rules — must follow

1. **One step at a time.** Work on a single step, finish it, then stop
   and report. Do not jump ahead to the next phase on your own.
2. **Explain in simple Banglish.** After finishing a step, explain what
   was done in simple Banglish (Bangla written in English letters) so
   every team member can follow it.
3. **Never invent results.** Report only numbers from real runs
   (actual executed code / training). No made-up accuracy, F1, charts
   or metrics. If something was not run, say it was not run.
4. **BanglaBarta is only for the final cross-dataset test.** Never use
   BanglaBarta for training, validation, tuning or model selection.
   Train/tune/test-split from BTTC only; evaluate on BanglaBarta once,
   at the end.
5. **No data leakage.**
   - Fit all transformers (vectorizers, scalers, etc.) on training
     data only — never on validation/test data.
   - Always use `random_state=42` where a `random_state` parameter
     exists (splits, models, etc.).
6. **Reusable code goes in `src/`, not only in notebooks.**
   Notebooks in `notebooks/` are for exploration/presentation; any
   reusable function must also exist as importable code in `src/`.

## Folder structure

| Folder | Kaj ki |
| --- | --- |
| `data/raw/` | Original dataset files, jemon-download kore rekha hoy (git e jabe na) |
| `data/processed/` | Clean/preprocessed data (git e jabe na) |
| `notebooks/` | EDA ar experiment notebook |
| `src/` | Reusable Python code (preprocessing, training, evaluation, explainability) |
| `models/` | Train kora model file (git e jabe na) |
| `reports/` | Metrics, chart, report output |
| `app/` | FastAPI app code |
| `tests/` | Test code |

## Notes

- Raw data files are not stored in this repository (see README.md for
  dataset sources and licences). `.venv/`, `data/` and `models/` are
  ignored in `.gitignore`.
- Dependencies are listed in `requirements.txt` (from the tech stack
  in README.md and the proposal). Install with:
  `pip install -r requirements.txt`
- Proposal PDF thakle `docs/` te rakha hobe. Jodi `docs/` na thake,
  agent bolbe PDF pora jay nai — andaj kore proposal banabe na.
- Git remote: `origin` =
  <https://github.com/nomancsediu/scamshield-bd>. Proti completed
  step er por ekhanei commit + push korte hobe (user er instruction).
  `.venv/`, `data/` ar `models/` kokhono push hobe na (gitignored).
