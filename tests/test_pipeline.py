import pandas as pd
import pytest

from review_intelligence.data import load_demo_reviews
from review_intelligence.pipeline import (
    STOP_WORDS,
    explain_review,
    predict_one,
    predict_reviews,
    train_and_evaluate,
    validate_training_reviews,
)


def test_classical_baselines_evaluate_and_predict():
    reviews = load_demo_reviews()
    bundle = train_and_evaluate(reviews)

    assert set(bundle.comparison["model"]) == {
        "BoW + Multinomial Naive Bayes",
        "TF-IDF + Logistic Regression",
    }
    assert 0.0 <= bundle.evaluation["accuracy"] <= 1.0
    assert 0.0 <= bundle.evaluation["macro_f1"] <= 1.0
    assert len(bundle.evaluation["test_reviews"]) == bundle.evaluation["test_rows"]

    result = predict_one(bundle.model, "The battery lasts all day and the sound is clear.")
    assert result["sentiment"] in {"positive", "negative"}
    assert 0.0 <= result["confidence"] <= 1.0

    batch = predict_reviews(bundle.model, reviews.head(3))
    assert len(batch) == 3
    assert batch["confidence"].between(0.0, 1.0).all()


def test_training_rejects_data_without_both_binary_classes():
    reviews = pd.DataFrame(
        {
            "review_text": ["Excellent quality", "Very comfortable"],
            "sentiment": ["positive", "positive"],
        }
    )

    with pytest.raises(ValueError, match="at least two positive and two negative"):
        train_and_evaluate(reviews)


def test_training_validation_rejects_rows_without_model_tokens():
    reviews = pd.DataFrame(
        {
            "review_text": ["the and", "a the", "in a", "the or"],
            "sentiment": ["positive", "positive", "negative", "negative"],
        }
    )

    with pytest.raises(ValueError, match="no usable terms"):
        validate_training_reviews(reviews)


def test_prediction_rejects_empty_review():
    bundle = train_and_evaluate(load_demo_reviews())

    with pytest.raises(ValueError, match="at least one word"):
        predict_one(bundle.model, "!!!")


def test_negation_terms_are_retained_and_review_explanation_returns_signals():
    assert {"not", "no", "never", "hardly", "barely"}.isdisjoint(STOP_WORDS)
    bundle = train_and_evaluate(load_demo_reviews())

    explanation = explain_review(bundle.model, "The sound is clear but the battery is awful.")

    assert explanation["known_feature_count"] > 0
    assert explanation["positive_features"]
    assert explanation["negative_features"]


def test_common_negated_reviews_are_not_predicted_as_positive():
    bundle = train_and_evaluate(load_demo_reviews())

    for text in (
        "This is not good.",
        "Does not keep tea hot.",
        "This barely works.",
        "This is hardly useful.",
    ):
        assert predict_one(bundle.model, text)["sentiment"] == "negative"
