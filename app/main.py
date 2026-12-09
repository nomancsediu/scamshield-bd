"""ScamShield BD FastAPI app.

Endpoints:
  GET  /            -> simple web page (app/static/index.html)
  POST /api/predict -> {label, confidence, probabilities}
  POST /api/explain -> {label, confidence, probabilities,
                        top_words, highlighted_html, safety_tip}

Final pipeline (models/final_pipeline.joblib) load kora hoy
ekbar, server shurur somoy.

Run (project root theke):
  .venv/bin/uvicorn app.main:app --reload
"""

import html
import re
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_pipeline.joblib"
STATIC_DIR = Path(__file__).resolve().parent / "static"

LABEL_ORDER = ["Normal", "Promotional", "Scam"]

SCAM_SAFETY_TIP = (
    "সতর্কতা: OTP, PIN বা পাসওয়ার্ড কারো সাথে শেয়ার করবেন না। "
    "সন্দেহজনক নম্বরে কল করবেন না এবং টাকা পাঠাবেন না।"
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Final model paoa jay nai: {MODEL_PATH}. "
        "Age src/tune.py chaliye models/final_pipeline.joblib banan."
    )

# Server shurur somoy ekbar-i load kora hoy
PIPELINE = joblib.load(MODEL_PATH)

app = FastAPI(title="ScamShield BD API")


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text khali rakha jabe na")
        return value


class TopWord(BaseModel):
    word: str
    weight: float


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    top_words: list[TopWord]
    highlighted_html: str
    safety_tip: str | None


def probabilities_for(text: str) -> dict[str, float]:
    """Pipeline er probability gula LABEL_ORDER onujayi sajay."""
    raw = PIPELINE.predict_proba([text])[0]
    classes = list(PIPELINE.classes_)
    return {
        label: float(raw[classes.index(label)]) for label in LABEL_ORDER
    }


def build_highlighted_html(text: str, top_words: list[dict]) -> str:
    """Top positive word gula <mark> diye sajay.

    Prottek tukra html.escape kora hoy, tai user er text e
    <script> thakleo seta code hishebe cholbe na.
    """
    highlighted_words = {
        item["word"] for item in top_words if item["weight"] > 0
    }

    parts = []
    for part in re.split(r"(\s+)", text):
        if not part:
            continue
        escaped = html.escape(part)
        if part.strip() and part in highlighted_words:
            parts.append(f"<mark>{escaped}</mark>")
        else:
            parts.append(escaped)
    return "".join(parts)


@app.post("/api/predict", response_model=PredictResponse)
def predict(request: TextRequest) -> PredictResponse:
    probabilities = probabilities_for(request.text)
    label = max(probabilities, key=probabilities.get)
    return PredictResponse(
        label=label,
        confidence=probabilities[label],
        probabilities=probabilities,
    )


@app.post("/api/explain", response_model=ExplainResponse)
def explain(request: TextRequest) -> ExplainResponse:
    # LIME import endpoint er bhitore, jate predict fast thake
    from src.explain import explain_text

    result = explain_text(request.text, PIPELINE, num_features=10)
    label = result["predicted_label"]

    return ExplainResponse(
        label=label,
        confidence=float(result["probabilities"][label]),
        probabilities=result["probabilities"],
        top_words=result["top_words"],
        highlighted_html=build_highlighted_html(
            request.text, result["top_words"]
        ),
        safety_tip=SCAM_SAFETY_TIP if label == "Scam" else None,
    )


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
