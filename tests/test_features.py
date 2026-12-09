import numpy as np
from sklearn.base import clone

from src.features import HandmadeFeatures, build_pipeline
from src.preprocess import TextNormalizer

TEXTS = [
    "অভিনন্দন ৫০০০ টাকা বোনাস পেতে ০১৭১২৩৪৫৬৭৮ নম্বরে কল করুন https://example.com",
    "আমি বাসায় পৌঁছে গেছি, পরে কল দিচ্ছি",
    "30GB মাত্র ২৯৯ টাকায় ডায়াল করুন",
    "আপনার বিকাশ অ্যাকাউন্টে টাকা পাঠাও",
]


def test_text_normalizer_replaces_placeholders():
    out = TextNormalizer().fit_transform(TEXTS)

    assert "<URL>" in out[0]
    assert "<PHONE>" in out[0]
    assert "<AMOUNT>" in out[0]


def test_handmade_features_detect_link_phone_amount():
    features = HandmadeFeatures().fit_transform(TEXTS)

    # Prottek row: [length, digit_ratio, has_link, has_phone, has_amount]
    assert list(features[0][2:]) == [1.0, 1.0, 1.0]  # link, phone, amount ache
    assert list(features[1][2:]) == [0.0, 0.0, 0.0]  # normal message e nai
    assert features[1][0] == len(TEXTS[1])


def test_pipeline_output_has_no_negative_values():
    # Naive Bayes negative value nite pare na, tai check kori
    pipeline = build_pipeline()
    X = pipeline.fit_transform(TEXTS)

    assert X.shape[0] == len(TEXTS)
    assert X.min() >= 0


def test_bangla_words_stay_together_in_word_tfidf():
    pipeline = build_pipeline()
    pipeline.fit(TEXTS)

    word_tfidf = pipeline.named_steps["features"].transformer_list[0][1][
        "tfidf"
    ]
    features = list(word_tfidf.get_feature_names_out())

    # Asto Bangla word thakte hobe (vowel sign e vanga na)
    assert "বিকাশ" in features
    assert "অ্যাকাউন্টে" in features
    assert "করুন" in features
    assert "ডায়াল" in features


def test_pipeline_can_be_cloned():
    # Clone kaj na korle cross-validation / tuning e somossa hobe
    cloned = clone(build_pipeline())
    assert cloned is not None


def test_handmade_values_are_numbers():
    features = HandmadeFeatures().fit_transform(TEXTS)
    assert np.issubdtype(features.dtype, np.number)
    assert features.shape == (len(TEXTS), 5)
