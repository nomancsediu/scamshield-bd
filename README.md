<div align="center">

<h1>ScamShield BD</h1>

<p><b>Explainable ML system to detect scam, promotional and normal Bangla SMS<br>targeting mobile financial service users in Bangladesh.</b></p>

<p>
  <img src="https://img.shields.io/badge/status-in%20development-orange" alt="Status: in development">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/FastAPI-app-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/course-CSE431%20Machine%20Learning-informational" alt="CSE431 Machine Learning">
</p>

<p>
  <a href="#about">About</a> ·
  <a href="#planned-features">Planned Features</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#tech-stack">Tech Stack</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#team">Team</a>
</p>

</div>

---

> [!NOTE]
> This project is **under active development** as part of CSE431 (Machine Learning), Fall 2026, Daffodil International University. Code, results and the live demo will be added as the work progresses.

## About

Scam SMS targeting bKash, Nagad and Rocket users are now very common in Bangladesh: fake bonus offers, "money sent by mistake" messages and requests for a PIN or OTP. Most spam filters are built for English and cannot tell a real telecom offer from a fake one.

**ScamShield BD** reads a Bangla SMS and classifies it as one of three classes:

<table>
  <tr>
    <th align="left">Class</th>
    <th align="left">Example</th>
  </tr>
  <tr>
    <td><b>Scam</b></td>
    <td>"অভিনন্দন! আপনার বিকাশ একাউন্টে ৫০০০ টাকা বোনাস জমা হয়েছে। পেতে এই নম্বরে কল করুন..."</td>
  </tr>
  <tr>
    <td><b>Promotional</b></td>
    <td>"30GB মাত্র ২৯৯ টাকায়, ডায়াল *121#"</td>
  </tr>
  <tr>
    <td><b>Normal</b></td>
    <td>"আমি বাসায় পৌঁছে গেছি, পরে কল দিচ্ছি।"</td>
  </tr>
</table>

It will also show **why**: the words that pushed the model towards its decision.

## Planned Features

- [ ] Three-class Bangla SMS classifier (Scam / Promotional / Normal)
- [ ] Comparison of 8+ ML models from 5+ algorithm families
- [ ] Hyperparameter tuning and cross-dataset evaluation
- [ ] Word-level explanations with LIME and SHAP
- [ ] REST API with FastAPI (`/api/predict`, `/api/explain`)
- [ ] Simple web page to paste an SMS and see the result

## Datasets

| Dataset | Role | Source |
| --- | --- | --- |
| BTTC: Bangla Tri-class Text Corpus | Training, validation and testing | [Mendeley Data](https://data.mendeley.com/datasets/5wrm959d6f) |
| BanglaBarta | Cross-dataset test only | [Mendeley Data](https://data.mendeley.com/datasets/jfkfbw3gzh) |

Raw data files are not stored in this repository. See each source for its licence.

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/LightGBM-02569B" alt="LightGBM">
  <img src="https://img.shields.io/badge/SHAP%20%2F%20LIME-explainability-8A2BE2" alt="SHAP / LIME">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
</p>

## Roadmap

| Phase | Work | Status |
| --- | --- | --- |
| 1 | Topic, datasets and problem statement | In progress |
| 2 | EDA and preprocessing | Not started |
| 3 | Baseline models | Not started |
| 4 | Tuning, evaluation and explainability | Not started |
| 5 | FastAPI app and integration | Not started |
| 6 | Report and presentation | Not started |

## Team

<table>
  <tr>
    <th align="left">Member</th>
    <th align="left">Student ID</th>
    <th align="left">Responsibility</th>
  </tr>
  <tr><td>Member 1</td><td>—</td><td>Problem, dataset and research</td></tr>
  <tr><td>Member 2</td><td>—</td><td>EDA and preprocessing</td></tr>
  <tr><td>Member 3</td><td>—</td><td>Model development</td></tr>
  <tr><td>Sajib Hasan</td><td>232-15-619</td><td>Tuning, evaluation and explainability</td></tr>
  <tr><td>Member 5</td><td>—</td><td>FastAPI app and integration</td></tr>
</table>

---

<div align="center">
  <sub>CSE431 Machine Learning · Fall 2026 · Daffodil International University</sub>
</div>
