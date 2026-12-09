"""Train 9 models on BTTC train set, evaluate on validation set.

- Same feature pipeline (src.features.build_pipeline) for every model
- 5-fold stratified CV only on the training set (bttc_train.csv)
- Final fit on full train, metrics on validation set
  (bttc_validation.csv). Test set is NOT touched here.
- Ridge Classifier and Linear SVM are wrapped in
  CalibratedClassifierCV so they also give probabilities (ROC-AUC).
- TF-IDF max_features = 2000 per branch, for speed. MLP hidden
  size 50 and max_iter 100, also for speed (documented choice).

Output:
  reports/model_comparison.csv
  reports/model_comparison.png
  reports/confusion_matrices.png

Run:  .venv/bin/python -m src.train
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

try:  # package hishebe import (from src.train import ...)
    from .features import build_pipeline
except ImportError:  # script hishebe chalale (python src/train.py)
    from features import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

LABEL_ORDER = ["Normal", "Promotional", "Scam"]
MAX_FEATURES = 2000

plt.rcParams["font.family"] = ["Noto Sans Bengali", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def get_models() -> dict:
    """9 ta model er nam ar estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Ridge Classifier": CalibratedClassifierCV(
            RidgeClassifier(random_state=42), cv=3
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(random_state=42), cv=3
        ),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "LightGBM": LGBMClassifier(
            random_state=42, n_jobs=-1, verbose=-1
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(50,), max_iter=100, random_state=42
        ),
    }


def make_pipeline(model) -> Pipeline:
    """Ekta model er jonno notun pipeline banai."""
    return Pipeline(
        [
            ("features", build_pipeline(max_features=MAX_FEATURES)),
            ("clf", model),
        ]
    )


def aligned_proba(pipeline, X) -> np.ndarray:
    """Model er probability gula LABEL_ORDER onujayi sajai."""
    proba_raw = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)
    proba = np.zeros((len(X), len(LABEL_ORDER)))
    for col, label in enumerate(LABEL_ORDER):
        proba[:, col] = proba_raw[:, classes.index(label)]
    return proba


def train_one_model(name, model, X_train, y_train, X_val, y_val):
    """Ekta model: 5-fold CV (train) + full fit + validation metrics."""
    # 1) 5-fold CV shudhu training set er upor
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipeline = make_pipeline(clone(model))
    start = time.perf_counter()
    cv_result = cross_validate(
        cv_pipeline, X_train, y_train, cv=cv, scoring="f1_macro"
    )
    cv_time = time.perf_counter() - start

    # 2) Full train set e fit kori
    pipeline = make_pipeline(clone(model))
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    # 3) Validation set e result dekhi (test set ekhane nai)
    y_pred = pipeline.predict(X_val)
    y_proba = aligned_proba(pipeline, X_val)

    recalls = recall_score(
        y_val, y_pred, labels=LABEL_ORDER, average=None, zero_division=0
    )
    scam_recall = recalls[LABEL_ORDER.index("Scam")]

    row = {
        "model": name,
        "cv_f1_macro_mean": cv_result["test_score"].mean(),
        "cv_f1_macro_std": cv_result["test_score"].std(),
        "cv_time_sec": cv_time,
        "train_time_sec": train_time,
        "precision_macro": precision_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_val, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(y_val, y_pred, average="macro", zero_division=0),
        "roc_auc_macro": roc_auc_score(
            y_val,
            y_proba,
            labels=LABEL_ORDER,
            multi_class="ovr",
            average="macro",
        ),
        "scam_recall": scam_recall,
    }
    matrix = confusion_matrix(y_val, y_pred, labels=LABEL_ORDER)
    return row, matrix


def plot_model_comparison(results: pd.DataFrame) -> None:
    """Validation macro F1 onujayi model gulo bar chart."""
    sorted_results = results.sort_values("f1_macro")

    plt.figure(figsize=(10, 6))
    plt.barh(sorted_results["model"], sorted_results["f1_macro"])
    plt.xlabel("Macro F1 (validation)")
    plt.title("Model comparison - macro F1 on validation set")
    plt.xlim(0, 1.0)

    for i, value in enumerate(sorted_results["f1_macro"]):
        plt.text(value + 0.01, i, f"{value:.3f}", va="center")

    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close()


def plot_confusion_matrices(matrices: dict) -> None:
    """9 model er confusion matrix, validation set er upor."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=LABEL_ORDER,
            yticklabels=LABEL_ORDER,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle("Confusion matrices on validation set")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(PROCESSED_DIR / "bttc_train.csv")
    validation = pd.read_csv(PROCESSED_DIR / "bttc_validation.csv")
    # Test set (bttc_test.csv) ekhane pora hocche NA.

    X_train, y_train = train["text"], train["label"]
    X_val, y_val = validation["text"], validation["label"]

    rows = []
    matrices = {}

    for name, model in get_models().items():
        print(f"Training: {name} ...", flush=True)
        row, matrix = train_one_model(
            name, model, X_train, y_train, X_val, y_val
        )
        rows.append(row)
        matrices[name] = matrix
        print(
            f"  done: val macro F1={row['f1_macro']:.3f}, "
            f"scam recall={row['scam_recall']:.3f}, "
            f"cv F1={row['cv_f1_macro_mean']:.3f} +- {row['cv_f1_macro_std']:.3f}",
            flush=True,
        )

    results = pd.DataFrame(rows).round(4)
    results.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results)
    plot_confusion_matrices(matrices)

    print("\nSaved:")
    print("  reports/model_comparison.csv")
    print("  reports/model_comparison.png")
    print("  reports/confusion_matrices.png")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
