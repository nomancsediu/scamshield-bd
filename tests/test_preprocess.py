import pandas as pd

from src.preprocess import (
    clean_dataset,
    normalize_text,
    remove_overlap,
    split_dataset,
)


def test_bangla_digits_become_english_digits():
    assert normalize_text("৫০০০") == "5000"
    assert normalize_text("আজ ১২৩৪৫৬") == "আজ 123456"


def test_extra_spaces_and_newlines_become_single_space():
    assert normalize_text("  একটা\n\n   মেসেজ  ") == "একটা মেসেজ"


def test_url_becomes_placeholder():
    text = normalize_text("অফার পেতে https://example.com/offer লিংকে যান")
    assert "<URL>" in text
    assert "example.com" not in text


def test_phone_with_bangla_digits_becomes_placeholder():
    text = normalize_text("সাহায্যের জন্য ০১৭১২৩৪৫৬৭৮ নম্বরে কল করুন")
    assert "<PHONE>" in text
    assert "০১৭" not in text


def test_money_amount_becomes_placeholder():
    assert normalize_text("৫০০০ টাকা বোনাস") == "<AMOUNT> বোনাস"
    assert normalize_text("মাত্র ২৯৯ টাকায়") == "মাত্র <AMOUNT>"
    assert normalize_text("pay 150tk now") == "pay <AMOUNT> now"


def test_otp_becomes_placeholder():
    assert normalize_text("আপনার OTP হলো 482910") == "আপনার OTP হলো <OTP>"
    assert normalize_text("ওটিপি নম্বর ১২৩৪৫৬") == "ওটিপি নম্বর <OTP>"


def test_normal_message_stays_same():
    text = "আমি বাসায় পৌঁছে গেছি, পরে কল দিচ্ছি।"
    assert normalize_text(text) == text


def test_clean_dataset_drops_empty_and_duplicates_after_normalization():
    df = pd.DataFrame(
        {
            "text": [
                "আমি বাসায় গেছি",
                "  আমি   বাসায় গেছি  ",  # space alada, kintu normalize er por same
                "",  # empty
                "৫০০ টাকা নাও",
                "500 টাকা নাও",  # Bangla digit alada, kintu normalize er por same
            ],
            "label": ["Normal", "Normal", "Scam", "Promotional", "Promotional"],
        }
    )

    cleaned = clean_dataset(df)

    assert list(cleaned["text"]) == ["আমি বাসায় গেছি", "<AMOUNT> নাও"]
    assert list(cleaned["label"]) == ["Normal", "Promotional"]


def test_remove_overlap_from_external_test():
    external = pd.DataFrame(
        {
            "text": ["শুভ জন্মদিন", "৩০জিবি অফার <AMOUNT>"],
            "label": ["Normal", "Promotional"],
        }
    )

    kept, overlap = remove_overlap({"শুভ জন্মদিন"}, external)

    assert overlap == ["শুভ জন্মদিন"]
    assert list(kept["text"]) == ["৩০জিবি অফার <AMOUNT>"]


def test_split_is_70_15_15_and_stratified():
    rows = []
    for label in ["Normal", "Promotional", "Scam"]:
        for i in range(100):
            rows.append({"text": f"মেসেজ {label} {i}", "label": label})
    df = pd.DataFrame(rows)

    train, validation, test = split_dataset(df)

    assert len(train) == 210
    assert len(validation) == 45
    assert len(test) == 45

    for part, per_class in [(train, 70), (validation, 15), (test, 15)]:
        counts = part["label"].value_counts().to_dict()
        assert counts == {
            "Normal": per_class,
            "Promotional": per_class,
            "Scam": per_class,
        }
