import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

NORMAL_TEXT = "আমি বাসায় পৌঁছে গেছি, পরে কল দিচ্ছি।"
PROMO_TEXT = "30GB মাত্র ২৯৯ টাকায়, ৩০ দিন মেয়াদ। কিনতে ডায়াল করুন"
SCAM_TEXT = (
    "আমি ভুল করে আপনার নম্বরে ১০০০০ টাকা পাঠিয়ে দিয়েছি, "
    "অনুগ্রহ করে ফেরত পাঠান"
)


def test_home_page_loads():
    response = client.get("/")

    assert response.status_code == 200
    assert "ScamShield BD" in response.text
    assert "message" in response.text


def test_predict_returns_label_and_confidence():
    response = client.post("/api/predict", json={"text": NORMAL_TEXT})

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "Normal"
    assert 0 <= data["confidence"] <= 1
    assert data["confidence"] == pytest.approx(
        max(data["probabilities"].values())
    )
    assert set(data["probabilities"]) == {"Normal", "Promotional", "Scam"}


def test_predict_promo_example():
    response = client.post("/api/predict", json={"text": PROMO_TEXT})

    assert response.status_code == 200
    assert response.json()["label"] == "Promotional"


def test_predict_rejects_empty_text():
    assert client.post("/api/predict", json={"text": ""}).status_code == 422
    assert client.post("/api/predict", json={"text": "   "}).status_code == 422
    assert client.post("/api/predict", json={}).status_code == 422


def test_predict_rejects_too_long_text():
    long_text = "ক" * 5001
    response = client.post("/api/predict", json={"text": long_text})

    assert response.status_code == 422


def test_explain_scam_gives_safety_tip_and_top_words():
    response = client.post("/api/explain", json={"text": SCAM_TEXT})

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "Scam"
    assert data["safety_tip"]
    assert data["top_words"]
    for item in data["top_words"]:
        assert "word" in item
        assert "weight" in item
    assert "<mark>" in data["highlighted_html"]


def test_explain_normal_has_no_safety_tip():
    response = client.post("/api/explain", json={"text": NORMAL_TEXT})

    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "Normal"
    assert data["safety_tip"] is None


def test_explain_escapes_user_html():
    text = "<script>alert(1)</script> আমি বাসায় গেছি"
    response = client.post("/api/explain", json={"text": text})

    assert response.status_code == 200
    highlighted = response.json()["highlighted_html"]
    assert "<script>" not in highlighted
    assert "&lt;script&gt;" in highlighted
