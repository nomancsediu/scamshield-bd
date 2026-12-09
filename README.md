<div align="center">

# ScamShield BD

**Explainable Bangla SMS classifier: Scam, Promotional or Normal, with the words that decided it.**

<p>
  <img src="https://img.shields.io/badge/status-working%20prototype-brightgreen" alt="Status: working prototype">
  <img src="https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/FastAPI-app-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/course-CSE431-informational" alt="CSE431 Machine Learning">
</p>

<p>
  <a href="#what-it-does">What it does</a> -
  <a href="#results">Results</a> -
  <a href="#how-it-works">How it works</a> -
  <a href="#quickstart">Quickstart</a> -
  <a href="#docker">Docker</a> -
  <a href="#api">API</a> -
  <a href="#team">Team</a>
</p>

</div>

---

Scam SMS targeting bKash, Nagad and Rocket users are common in Bangladesh: fake bonus offers, "money sent by mistake" messages, and requests for a PIN or OTP. Most spam filters are built for English.

**ScamShield BD** reads a Bangla SMS, predicts its class, and explains the decision with the words that pushed the model one way or the other.

## What it does

| Class | Example |
| --- | --- |
| **Scam** | অভিনন্দন! আপনার বিকাশ একাউন্টে ৫০০০ টাকা বোনাস জমা হয়েছে। পেতে এই নম্বরে কল করুন... |
| **Promotional** | 30GB মাত্র ২৯৯ টাকায়, ডায়াল *121# |
| **Normal** | আমি বাসায় পৌঁছে গেছি, পরে কল দিচ্ছি। |

For every message the app shows:

- the predicted class and its confidence,
- probabilities for all three classes,
- the top words from LIME, highlighted inside the message,
- a short safety tip when the class is Scam.

## Results

All numbers below come from real runs (see `reports/`). The final model is a tuned and calibrated Linear SVM.

### Final model on held-out data

| Evaluation | Macro F1 | Scam recall | ROC-AUC |
| --- | --- | --- | --- |
| BTTC test set (in-domain) | **0.9357** | **0.9242** | 0.9923 |
| BanglaBarta (external, never used for training) | 0.6575 | 0.6104 | 0.8107 |

The proposal target was scam recall of 0.90 or more. BTTC test reaches 0.9242. BanglaBarta is much lower, and that is the honest result: it is a different source with different wording and templates, and 46 messages that also appear in BTTC were removed before the external test. It is not used for tuning. The full analysis is in `reports/final_evaluation.md`.

### Model comparison (validation macro F1, 9 baseline models)

| Model | Macro F1 | Scam recall |
| --- | --- | --- |
| Linear SVM | 0.9315 | 0.9217 |
| Logistic Regression | 0.9291 | 0.9268 |
| Ridge Classifier | 0.9268 | 0.9242 |
| Random Forest | 0.9262 | 0.9217 |
| LightGBM | 0.9231 | 0.9217 |
| MLP | 0.9188 | 0.9091 |
| KNN | 0.9179 | 0.8813 |
| Decision Tree | 0.8786 | 0.8636 |
| AdaBoost | 0.8676 | 0.8687 |

After tuning (RandomizedSearchCV on the training set only), Linear SVM reached validation scam recall **0.9343**. It was chosen over LightGBM: F1 difference was under 0.002, scam recall was higher, and linear coefficients make the model explainable. It is wrapped in `CalibratedClassifierCV` so it also returns probabilities.

## How it works

1. **Data**: BTTC is the main dataset. BanglaBarta is kept aside for the final external test only. Labels are mapped to Scam, Promotional, Normal (Smishing becomes Scam).
2. **Preprocessing** (`src/preprocess.py`): Unicode NFC normalization, Bangla digits to English digits, phone/URL/money/OTP replaced with placeholders, empty and duplicate rows removed after normalization, then a stratified 70/15/15 split with `random_state=42`.
3. **Features** (`src/features.py`): one scikit-learn pipeline with word TF-IDF (1-2 grams, whitespace token pattern so Bangla words are not split at vowel signs), char TF-IDF (2-5 grams), and handmade features (length, digit ratio, has_link, has_phone, has_amount) scaled with MinMaxScaler. All fitted on training data only.
4. **Models** (`src/train.py`): 9 models on the same pipeline with 5-fold stratified CV on the training set.
5. **Tuning and final model** (`src/tune.py`): RandomizedSearchCV for Logistic Regression, Linear SVM and LightGBM, selection using validation scam recall and macro F1, then one evaluation on BTTC test and one on BanglaBarta. Saved with joblib.
6. **Explainability** (`src/explain.py`): LIME for single messages, linear coefficients and SHAP for global word importance.
7. **App** (`app/main.py`): FastAPI with `/api/predict` and `/api/explain`, plus a small web page.

## Project structure

```
scamshield-bd/
├── app/
│   ├── main.py              # FastAPI app (predict + explain)
│   └── static/              # index.html, style.css, app.js
├── src/
│   ├── data.py              # raw CSV to text,label
│   ├── preprocess.py        # normalize, clean, split
│   ├── features.py          # TF-IDF + handmade features pipeline
│   ├── train.py             # 9 baseline models with CV
│   ├── tune.py              # tuning, final model, test evaluation
│   └── explain.py           # LIME, SHAP, coefficients
├── tests/                   # pytest (preprocessing, features, API)
├── notebooks/01_eda.ipynb    # BTTC EDA
├── reports/                 # metrics, charts, final evaluation
├── docs/                    # project proposal
├── data/                    # raw and processed data (not in git)
├── models/                  # saved pipeline (not in git)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Datasets

| Dataset | Size | Use |
| --- | --- | --- |
| [BTTC](https://data.mendeley.com/datasets/5wrm959d6f) | 10,283 messages (Normal 3,904, Promotional 3,695, Scam 2,684) | Training, validation, testing |
| [BanglaBarta](https://data.mendeley.com/datasets/jfkfbw3gzh) | 2,772 SMS (Smishing, Promotional, Normal) | Final external test only |

Raw data is not stored in this repository. After cleaning, BTTC has 10,113 messages and the external BanglaBarta test has 1,047 messages. Dataset sources and licence notes are in `reports/data_sources.md`.

## Quickstart

Requires Python 3.13 (or 3.10+).

```bash
git clone https://github.com/nomancsediu/scamshield-bd.git
cd scamshield-bd

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the dataset CSVs in `data/raw/` as `bttc.csv` and `banglabarta.csv` (see `src/data.py` for the expected columns), then rebuild the processed data and the model:

```bash
python -m src.preprocess   # splits + external test files
python -m src.train        # baseline comparison
python -m src.tune         # tuning + final model + test evaluation
```

Run the app:

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. The app needs `models/final_pipeline.joblib`, which is created by `src.tune.py` and is not stored in git.

## Docker

```bash
# model file ta age models/ e rakhte hobe
docker compose up -d --build
```

The app runs on port 8000. `models/` is mounted read-only, so a new model file is picked up without rebuilding the image.

## API

`POST /api/predict`

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "আমি বাসায় পৌঁছে গেছি"}'
```

```json
{
  "label": "Normal",
  "confidence": 0.689,
  "probabilities": {"Normal": 0.689, "Promotional": 0.015, "Scam": 0.296}
}
```

`POST /api/explain` returns the same fields plus `top_words`, `highlighted_html` and `safety_tip` (only when the class is Scam).

Input is validated with Pydantic: text must be 1 to 5000 characters and not blank. Interactive docs are at `/docs`.

## Tests

```bash
python -m pytest tests -q
```

24 tests cover preprocessing (Bangla digits, placeholders, deduplication, overlap removal, stratified split), features (Bangla word tokens stay intact, non-negative output for Naive Bayes), and the API (validation, predict, explain, HTML escaping).

## Explainability

- **LIME** per message, with whitespace tokenization so Bangla words stay whole.
- **Coefficients** per class from the calibrated Linear SVM ensemble.
- **SHAP** mean absolute values for global importance.

Charts: `reports/lime_example_scam.png`, `reports/coef_top_features.png`, `reports/shap_top_features.png`.

## Limitations and future work

- The user copies and pastes the SMS. The app does not read the phone inbox.
- Links and phone numbers are not checked against a live blacklist.
- Text only. Scam calls and image scams are out of scope.
- Scammers keep changing wording, so the model will need new data over time.
- External performance (BanglaBarta) is much lower than in-domain, which is expected under distribution shift.
- Future: an Android app, blacklist checks, Bangla transformer models such as BanglaBERT, and regular retraining.

## Team

**Team Semicolons**, CSE431 Machine Learning, Fall 2026, Daffodil International University.

- Sajib Hasan (232-15-619): tuning, evaluation and explainability
- Other contributors: see the commit history on GitHub

Proposal: `docs/ScamShield BD Project Proposal (CSE431) .pdf`. Working notes for agents: `AGENTS.md`.
