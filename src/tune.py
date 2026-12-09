"""Tune Logistic Regression, Linear SVM and LightGBM, pick final model.

Order of work (important):
  1. RandomizedSearchCV on the TRAINING set only (3-fold CV inside).
  2. Compare tuned vs baseline (reports/model_comparison.csv) on
     the VALIDATION set.
  3. Choose the final model from validation results.
  4. THEN evaluate the final model once on BTTC test and once on
     BanglaBarta. Test results are never used to re-tune.

Outputs:
  reports/tuning_comparison.csv
  reports/final_evaluation.md
  reports/wrong_predictions.csv
  models/final_pipeline.joblib

Run:  .venv/bin/python -m src.tune
(module hishebe chalale pipeline pickle e src.* module name thikmoto save hoy)
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

try:  # package hishebe import (from src.tune import ...)
    from .train import LABEL_ORDER, aligned_proba, make_pipeline
except ImportError:  # script hishebe chalale (python src/tune.py)
    from train import LABEL_ORDER, aligned_proba, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

TUNED_MODEL_NAMES = ["Logistic Regression", "Linear SVM", "LightGBM"]


def get_tuning_spaces() -> dict:
    """Prottek model er jonno search space.

    Speed note: LightGBM er candidate parallel (n_jobs=-1 onno
    model er moto) chalale worker gulo memory/swap e atke jay.
    Tai LightGBM search serial (n_jobs=1) rakha hoise, LightGBM
    nijei bhitore onek core use kore. Candidate o kom (5).
    """
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                # alpha = 1/C (notun sklearn e C deprecated)
                "clf__alpha": loguniform(0.1, 10.0),
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 12,
            "n_jobs": -1,
        },
        "Linear SVM": {
            "estimator": LinearSVC(random_state=42),
            "params": {
                "clf__C": loguniform(0.05, 2.0),
                "clf__class_weight": [None, "balanced"],
            },
            "n_iter": 12,
            "n_jobs": -1,
        },
        "LightGBM": {
            "estimator": LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
            "params": {
                "clf__n_estimators": randint(50, 101),
                "clf__learning_rate": uniform(0.05, 0.10),
                "clf__num_leaves": randint(15, 64),
                "clf__max_depth": [3, 5, 7, -1],
                "clf__min_child_samples": randint(10, 51),
                "clf__colsample_bytree": uniform(0.6, 0.4),
            },
            "n_iter": 5,
            "n_jobs": 1,
        },
    }


def aligned_scores(pipeline, X):
    """Probability thakle probability, na thakle decision score dei.
    Plain Linear SVM er predict_proba nai, tai decision_function use kori."""
    classes = list(pipeline.classes_)
    if hasattr(pipeline, "predict_proba"):
        scores_raw = pipeline.predict_proba(X)
    else:
        scores_raw = pipeline.decision_function(X)
    scores = np.zeros((len(X), len(LABEL_ORDER)))
    for col, label in enumerate(LABEL_ORDER):
        scores[:, col] = scores_raw[:, classes.index(label)]
    return scores


def validation_metrics(pipeline, X_val, y_val) -> dict:
    """Validation set e ekta fitted pipeline er sob metric."""
    y_pred = pipeline.predict(X_val)
    y_proba = aligned_scores(pipeline, X_val)
    recalls = recall_score(
        y_val, y_pred, labels=LABEL_ORDER, average=None, zero_division=0
    )
    # ROC-AUC: prottek class er jonno alada kore, tarpore average.
    # (Decision score eo kaj kore, probability sum=1 lagbe na.)
    aucs = []
    for col, label in enumerate(LABEL_ORDER):
        y_binary = (np.asarray(y_val) == label).astype(int)
        aucs.append(roc_auc_score(y_binary, y_proba[:, col]))

    return {
        "precision_macro": precision_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_val, y_pred, average="macro", zero_division=0),
        "roc_auc_macro": float(np.mean(aucs)),
        "scam_recall": recalls[LABEL_ORDER.index("Scam")],
    }


def tune_one_model(name, spec, X_train, y_train, X_val, y_val):
    """RandomizedSearchCV chalai, tarpore validation e dekhi."""
    print(f"Tuning: {name} ({spec['n_iter']} candidates) ...", flush=True)
    pipeline = make_pipeline(clone(spec["estimator"]))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        pipeline,
        spec["params"],
        n_iter=spec["n_iter"],
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=spec["n_jobs"],
        refit=True,
    )

    start = time.perf_counter()
    search.fit(X_train, y_train)
    search_time = time.perf_counter() - start

    metrics = validation_metrics(search.best_estimator_, X_val, y_val)
    clean_params = {
        key.replace("clf__", ""): (
            float(value) if isinstance(value, np.floating) else value
        )
        for key, value in search.best_params_.items()
    }
    print(
        f"  done in {search_time:.0f}s: best CV F1={search.best_score_:.4f}, "
        f"val F1={metrics['f1_macro']:.4f}, "
        f"val scam recall={metrics['scam_recall']:.4f}",
        flush=True,
    )
    return {
        "model": name,
        "best_params": clean_params,
        "tuning_cv_f1": search.best_score_,
        "search_time_sec": search_time,
        "best_estimator": search.best_estimator_,
        **metrics,
    }


def load_before_results() -> pd.DataFrame:
    """Baseline (tuning er age) result, model_comparison.csv theke."""
    results = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    before = results[results["model"].isin(TUNED_MODEL_NAMES)].copy()
    before["stage"] = "before"
    return before


def choose_final_model(after_results: list[dict]) -> dict:
    """Final model choose kori validation dekhe (test dekhe na).

    Niyom:
    - Age scam recall >= 0.90 ache emon model dekhi (jodi thake).
    - Logistic Regression ar Linear SVM coefficient diye explain
      kora jay. LightGBM tree ensemble, direct word coefficient nai.
    - LightGBM er F1 jodi linear model theke 0.005 er cheye kom
      beshi hoy, tahole explainable linear model tai choose kori.
    """
    explainable = {"Logistic Regression", "Linear SVM"}

    candidates = list(after_results)
    good_recall = [r for r in candidates if r["scam_recall"] >= 0.90]
    pool = good_recall if good_recall else candidates

    best_overall = max(pool, key=lambda r: r["f1_macro"])
    linear_pool = [r for r in pool if r["model"] in explainable]
    if not linear_pool:
        return best_overall

    best_linear = max(linear_pool, key=lambda r: r["f1_macro"])
    if best_overall["model"] in explainable:
        return best_overall
    if best_overall["f1_macro"] - best_linear["f1_macro"] < 0.005:
        return best_linear
    return best_overall


def build_final_pipeline(chosen: dict):
    """Best model diye final pipeline banai + full train e fit kori."""
    tuned_clf = chosen["best_estimator"].named_steps["clf"]
    if chosen["model"] == "Linear SVM":
        # Probability pawar jonno calibration lagbe
        final_clf = CalibratedClassifierCV(clone(tuned_clf), cv=3)
    else:
        final_clf = clone(tuned_clf)

    pipeline = make_pipeline(final_clf)
    return pipeline


def evaluate_final(pipeline, path: Path, source_name: str):
    """Final model ekbar evaluate kori. Wrong prediction o dei."""
    data = pd.read_csv(path)
    X, y_true = data["text"], data["label"]

    y_pred = pipeline.predict(X)
    y_proba = aligned_proba(pipeline, X)
    recalls = recall_score(
        y_true, y_pred, labels=LABEL_ORDER, average=None, zero_division=0
    )

    metrics = {
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc_macro": roc_auc_score(
            y_true,
            y_proba,
            labels=LABEL_ORDER,
            multi_class="ovr",
            average="macro",
        ),
        "scam_recall": recalls[LABEL_ORDER.index("Scam")],
    }

    wrong = pd.DataFrame(
        {
            "source": source_name,
            "text": X.values,
            "true_label": y_true.values,
            "predicted_label": y_pred,
        }
    )
    wrong = wrong[wrong["true_label"] != wrong["predicted_label"]]

    per_class = {
        label: recalls[LABEL_ORDER.index(label)] for label in LABEL_ORDER
    }
    class_counts = y_true.value_counts().to_dict()
    return metrics, wrong, per_class, class_counts


def markdown_table(df: pd.DataFrame) -> str:
    """DataFrame theke simple markdown table banai."""
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "|" + "---|" * len(df.columns),
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def write_final_report(
    before: pd.DataFrame,
    after_rows: list[dict],
    chosen: dict,
    test_metrics: dict,
    external_metrics: dict,
    external_per_class: dict,
    external_counts: dict,
    wrong: pd.DataFrame,
) -> None:
    after_table = pd.DataFrame(
        [
            {
                "model": r["model"],
                "f1_macro": round(r["f1_macro"], 4),
                "scam_recall": round(r["scam_recall"], 4),
                "roc_auc_macro": round(r["roc_auc_macro"], 4),
            }
            for r in after_rows
        ]
    )

    if chosen["model"] == "Linear SVM":
        explain_note = (
            "Linear SVM word coefficient diye explain kora jay: "
            "kon word kon class er dike beshi weight pacche dekha jay. "
            "Probability er jonno CalibratedClassifierCV wrap kora hoise."
        )
    elif chosen["model"] == "Logistic Regression":
        explain_note = (
            "Logistic Regression word coefficient diye explain kora jay: "
            "prottek class er jonno kon word koto weight pacche dekha jay."
        )
    else:
        explain_note = (
            "LightGBM tree ensemble, tai direct word coefficient nai. "
            "Explain korte SHAP lagbe."
        )

    f1_drop = test_metrics["f1_macro"] - external_metrics["f1_macro"]
    worst_label = min(external_per_class, key=external_per_class.get)

    lines = [
        "# Final model evaluation",
        "",
        "## Tuning: before vs after (validation set)",
        "",
        "Before: `reports/model_comparison.csv` (baseline, 5-fold CV).",
        "After: RandomizedSearchCV er pore best model (3-fold CV tuning).",
        "",
        "### Before",
        "",
        markdown_table(
            before[["model", "f1_macro", "scam_recall", "roc_auc_macro"]].round(4)
        ),
        "",
        "### After tuning",
        "",
        markdown_table(after_table),
        "",
        "### Best params",
        "",
    ]
    for r in after_rows:
        lines.append(f"- **{r['model']}**: `{r['best_params']}`")
    lines += [
        "",
        "## Final model choice",
        "",
        f"**Chosen: {chosen['model']}**",
        "",
        f"- Validation macro F1: {chosen['f1_macro']:.4f}",
        f"- Validation scam recall: {chosen['scam_recall']:.4f}",
        f"- Explainability: {explain_note}",
        "",
        "## BTTC test set (ekbar evaluate kora hoise)",
        "",
        f"- Precision (macro): {test_metrics['precision_macro']:.4f}",
        f"- Recall (macro): {test_metrics['recall_macro']:.4f}",
        f"- F1 (macro): {test_metrics['f1_macro']:.4f}",
        f"- ROC-AUC (macro): {test_metrics['roc_auc_macro']:.4f}",
        f"- Scam recall: {test_metrics['scam_recall']:.4f}",
        "",
        "## BanglaBarta external test (ekbar evaluate kora hoise)",
        "",
        f"- Precision (macro): {external_metrics['precision_macro']:.4f}",
        f"- Recall (macro): {external_metrics['recall_macro']:.4f}",
        f"- F1 (macro): {external_metrics['f1_macro']:.4f}",
        f"- ROC-AUC (macro): {external_metrics['roc_auc_macro']:.4f}",
        f"- Scam recall: {external_metrics['scam_recall']:.4f}",
        "",
        "Per-class recall on BanglaBarta:",
        "",
    ]
    for label in LABEL_ORDER:
        lines.append(
            f"- {label}: {external_per_class[label]:.4f} "
            f"({external_counts.get(label, 0)} messages)"
        )
    lines += [
        "",
        "## BanglaBarta score komle karon (honest analysis)",
        "",
        f"- BTTC test theke BanglaBarta te macro F1 {f1_drop:.4f} komeche.",
        f"- Sobcheye kharap class: {worst_label} "
        f"(recall {external_per_class[worst_label]:.4f}).",
        f"- BanglaBarta external test e class balance alada: "
        f"{external_counts}. BTTC train e class pray balanced chilo.",
        "- BanglaBarta onno source theke asha data (operator SMS), "
        "BTTC SMS + Telegram channel theke asha. Word ar template "
        "alada hole score komte pare (distribution shift).",
        "- BTTC er sathe mil thaka 46 ta message overlap hishebe "
        "bad deya hoyeche, tai ekhane leakage diye score baranor "
        "sujog nai.",
        "- Test result dekhe abar tune kora hoy nai. Final model "
        "tuning er somoy-i validation dekhe choose kora hoyeche.",
        "",
        f"Wrong predictions: {len(wrong)} ta "
        "(`reports/wrong_predictions.csv` te ache).",
        "",
    ]

    path = REPORTS_DIR / "final_evaluation.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(PROCESSED_DIR / "bttc_train.csv")
    validation = pd.read_csv(PROCESSED_DIR / "bttc_validation.csv")
    X_train, y_train = train["text"], train["label"]
    X_val, y_val = validation["text"], validation["label"]

    # 1) Tuning (shudhu training set)
    after_rows = []
    for name, spec in get_tuning_spaces().items():
        result = tune_one_model(
            name, spec, X_train, y_train, X_val, y_val,
        )
        after_rows.append(result)

    # Before vs after table save kori
    before = load_before_results()
    comparison_rows = []
    for _, row in before.iterrows():
        comparison_rows.append(
            {
                "model": row["model"],
                "stage": "before",
                "cv_f1_macro": row["cv_f1_macro_mean"],
                "cv_folds": 5,
                "precision_macro": row["precision_macro"],
                "recall_macro": row["recall_macro"],
                "f1_macro": row["f1_macro"],
                "roc_auc_macro": row["roc_auc_macro"],
                "scam_recall": row["scam_recall"],
                "best_params": "baseline default",
            }
        )
    for r in after_rows:
        comparison_rows.append(
            {
                "model": r["model"],
                "stage": "after",
                "cv_f1_macro": r["tuning_cv_f1"],
                "cv_folds": 3,
                "precision_macro": r["precision_macro"],
                "recall_macro": r["recall_macro"],
                "f1_macro": r["f1_macro"],
                "roc_auc_macro": r["roc_auc_macro"],
                "scam_recall": r["scam_recall"],
                "best_params": str(r["best_params"]),
            }
        )
    comparison = pd.DataFrame(comparison_rows).round(4)
    comparison.to_csv(REPORTS_DIR / "tuning_comparison.csv", index=False)
    print("\nBefore vs after (validation):")
    print(comparison.to_string(index=False), flush=True)

    # 2) Final model choose kori (validation dekhe)
    chosen = choose_final_model(after_rows)
    print(f"\nChosen final model: {chosen['model']}", flush=True)

    # 3) Final pipeline full train e fit + joblib save
    final_pipeline = build_final_pipeline(chosen)
    final_pipeline.fit(X_train, y_train)
    joblib.dump(final_pipeline, MODELS_DIR / "final_pipeline.joblib")
    print("Saved: models/final_pipeline.joblib", flush=True)

    # 4) Ekbar BTTC test, ekbar BanglaBarta. Bar bar na.
    test_metrics, test_wrong, _, _ = evaluate_final(
        final_pipeline, PROCESSED_DIR / "bttc_test.csv", "bttc_test"
    )
    print(f"BTTC test macro F1: {test_metrics['f1_macro']:.4f}", flush=True)

    external_metrics, external_wrong, per_class, counts = evaluate_final(
        final_pipeline,
        PROCESSED_DIR / "banglabarta_test.csv",
        "banglabarta",
    )
    print(
        f"BanglaBarta macro F1: {external_metrics['f1_macro']:.4f}",
        flush=True,
    )

    wrong_predictions = pd.concat([test_wrong, external_wrong], ignore_index=True)
    wrong_predictions.to_csv(
        REPORTS_DIR / "wrong_predictions.csv", index=False, encoding="utf-8"
    )

    write_final_report(
        before,
        after_rows,
        chosen,
        test_metrics,
        external_metrics,
        per_class,
        counts,
        wrong_predictions,
    )
    print("Saved: reports/tuning_comparison.csv")
    print("Saved: reports/wrong_predictions.csv")
    print("Saved: reports/final_evaluation.md")


if __name__ == "__main__":
    main()
