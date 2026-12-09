"""Explain the final pipeline: LIME (single) + coefficients/SHAP (global).

Final model: calibrated Linear SVM (models/final_pipeline.joblib).

- LIME: one message at a time. split_expression is whitespace, so
  Bangla words stay together (no splitting at vowel signs).
- Global coefficients: the Linear SVM estimators inside the
  calibrated ensemble have coef_ per class. Average them and show
  the top positive features per class.
- SHAP: shap.LinearExplainer on the first calibrated LinearSVC
  estimator (decision scores; calibration is monotonic per class,
  so ranking is the same idea). Mean |SHAP| per class is plotted.

Outputs:
  reports/lime_example_scam.png
  reports/coef_top_features.png
  reports/shap_top_features.png

Run:  .venv/bin/python -m src.explain
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer

try:  # package hishebe import (from src.explain import ...)
    from .train import LABEL_ORDER, aligned_proba
except ImportError:  # script hishebe chalale (python src/explain.py)
    from train import LABEL_ORDER, aligned_proba

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
PROCESSED_DIR = ROOT / "data" / "processed"
HANDMADE_NAMES = [
    "handmade:length",
    "handmade:digit_ratio",
    "handmade:has_link",
    "handmade:has_phone",
    "handmade:has_amount",
]

plt.rcParams["font.family"] = ["Noto Sans Bengali", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_final_pipeline(path: Path = MODELS_DIR / "final_pipeline.joblib"):
    return joblib.load(path)


# ---------------- LIME (single message) ----------------

def make_lime_explainer() -> LimeTextExplainer:
    """Whitespace diye word kata hoy, tai Bangla word bhangbe na."""
    return LimeTextExplainer(
        class_names=LABEL_ORDER,
        split_expression=r"\s+",
    )


def explain_text(text: str, pipeline, num_features: int = 10) -> dict:
    """Ekta message explain kore. Top word ar weight return kore."""
    proba = aligned_proba(pipeline, [text])[0]
    predicted = LABEL_ORDER[int(np.argmax(proba))]

    explainer = make_lime_explainer()
    explanation = explainer.explain_instance(
        text,
        lambda texts: aligned_proba(pipeline, texts),
        num_features=num_features,
        num_samples=5000,
        top_labels=1,
    )

    label_index = LABEL_ORDER.index(predicted)
    top_words = [
        {"word": str(word), "weight": float(weight)}
        for word, weight in explanation.as_list(label=label_index)
    ]

    return {
        "text": text,
        "predicted_label": predicted,
        "probabilities": {
            label: float(proba[i]) for i, label in enumerate(LABEL_ORDER)
        },
        "top_words": top_words,
    }


def save_lime_plot(text: str, pipeline, path: Path) -> None:
    """Scam example er LIME chart save kori."""
    proba = aligned_proba(pipeline, [text])[0]
    label_index = int(np.argmax(proba))

    explainer = make_lime_explainer()
    explanation = explainer.explain_instance(
        text,
        lambda texts: aligned_proba(pipeline, texts),
        num_features=10,
        num_samples=5000,
        top_labels=1,
    )

    figure = explanation.as_pyplot_figure(label=label_index)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


# ---------------- Global: coefficients ----------------

def get_feature_names(pipeline) -> list[str]:
    """Word TF-IDF + char TF-IDF + handmade feature er nam."""
    union = pipeline.named_steps["features"].named_steps["features"]
    word_tfidf = union.transformer_list[0][1].named_steps["tfidf"]
    char_tfidf = union.transformer_list[1][1].named_steps["tfidf"]

    names = [f"word:{name}" for name in word_tfidf.get_feature_names_out()]
    names += [f"char:{name}" for name in char_tfidf.get_feature_names_out()]
    names += HANDMADE_NAMES
    return names


def coef_table(pipeline) -> pd.DataFrame:
    """Calibrated SVM gulo r coef average kore ekta table banai."""
    calibrated = pipeline.named_steps["clf"].calibrated_classifiers_

    coef_by_label = {label: [] for label in LABEL_ORDER}
    for item in calibrated:
        estimator = item.estimator
        for row, label in enumerate(estimator.classes_):
            coef_by_label[label].append(estimator.coef_[row])

    table = pd.DataFrame(
        {
            label: np.mean(coefs, axis=0)
            for label, coefs in coef_by_label.items()
        }
    )
    table.index = get_feature_names(pipeline)
    return table[LABEL_ORDER]


# ---------------- Global: SHAP ----------------

def shap_importance(pipeline, background_texts, texts) -> pd.DataFrame:
    """Mean |SHAP| per feature per class table banai."""
    features = pipeline.named_steps["features"]
    estimator = pipeline.named_steps["clf"].calibrated_classifiers_[0].estimator

    background = features.transform(background_texts)
    X = features.transform(texts)

    explainer = shap.LinearExplainer(estimator, background)
    values = explainer.shap_values(X)

    if isinstance(values, list):  # purono shap style: per class list
        shap_array = np.stack(values, axis=2)
    else:
        shap_array = np.asarray(values)  # shape: (samples, features, classes)

    # Class gula LABEL_ORDER onujayi sajai
    mean_abs = {}
    for col, label in enumerate(estimator.classes_):
        target = LABEL_ORDER.index(label)
        mean_abs[target] = np.mean(np.abs(shap_array[:, :, col]), axis=0)

    table = pd.DataFrame(
        {label: mean_abs[i] for i, label in enumerate(LABEL_ORDER)}
    )
    table.index = get_feature_names(pipeline)
    return table


# ---------------- Plot helper ----------------

def save_top_plot(table: pd.DataFrame, xlabel: str, title: str, path: Path) -> None:
    """Prottek class er top 15 feature er positive bar chart."""
    top_data = {}
    for label in LABEL_ORDER:
        top = table[label].sort_values(ascending=False).head(15)
        top_data[label] = (list(top.index), list(top.values))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, label in zip(axes, LABEL_ORDER):
        names, values = top_data[label]
        ax.barh(names[::-1], values[::-1])
        ax.set_title(label)
        ax.set_xlabel(xlabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def top_positive_features(table: pd.DataFrame, label: str, n: int = 15) -> list:
    top = table[label].sort_values(ascending=False).head(n)
    return [(str(name), float(value)) for name, value in top.items()]


# ---------------- Main ----------------

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = load_final_pipeline()

    # --- LIME: validation theke prottek class er ekta kore thik example
    validation = pd.read_csv(PROCESSED_DIR / "bttc_validation.csv")
    predictions = pipeline.predict(validation["text"])
    validation = validation.assign(prediction=predictions)

    for label in LABEL_ORDER:
        row = validation[
            (validation["label"] == label)
            & (validation["prediction"] == label)
        ].iloc[0]
        result = explain_text(row["text"], pipeline)
        print(f"\n=== LIME: {label} example ===")
        print("Text:", result["text"][:160])
        print("Predicted:", result["predicted_label"], result["probabilities"])
        print("Top words:")
        for item in result["top_words"]:
            print(f"  {item['word']}: {item['weight']:.4f}")

        if label == "Scam":
            save_lime_plot(
                row["text"], pipeline, REPORTS_DIR / "lime_example_scam.png"
            )

    # --- Global coefficients
    coef = coef_table(pipeline)
    save_top_plot(
        coef,
        "Coefficient (positive = oi class er dike)",
        "Top features per class (Linear SVM coefficients)",
        REPORTS_DIR / "coef_top_features.png",
    )
    print("\n=== Top coefficient features per class ===")
    for label in LABEL_ORDER:
        print(label, top_positive_features(coef, label, n=10))

    # --- Global SHAP
    train = pd.read_csv(PROCESSED_DIR / "bttc_train.csv")
    shap_table = shap_importance(
        pipeline,
        background_texts=train["text"].head(100),
        texts=validation["text"],
    )
    save_top_plot(
        shap_table,
        "Mean |SHAP|",
        "Top features per class (mean |SHAP|)",
        REPORTS_DIR / "shap_top_features.png",
    )
    print("\n=== Top SHAP features per class ===")
    for label in LABEL_ORDER:
        print(label, top_positive_features(shap_table, label, n=10))

    print("\nSaved: reports/lime_example_scam.png")
    print("Saved: reports/coef_top_features.png")
    print("Saved: reports/shap_top_features.png")


if __name__ == "__main__":
    main()
