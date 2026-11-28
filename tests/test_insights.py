import pandas as pd

from review_intelligence.data import load_demo_reviews
from review_intelligence.insights import (
    VERDICT_AVERAGE,
    VERDICT_AVOID,
    VERDICT_RECOMMENDED,
    build_buying_guide,
    customer_verdict,
    surety_level,
)
from review_intelligence.pipeline import predict_reviews, train_and_evaluate
from review_intelligence.ui import customer_batch_table


def test_customer_verdict_and_surety_thresholds_are_inclusive():
    assert customer_verdict(65) == VERDICT_RECOMMENDED
    assert customer_verdict(45) == VERDICT_AVERAGE
    assert customer_verdict(44.99) == VERDICT_AVOID
    assert surety_level(0.80) == "High Surety"
    assert surety_level(0.60) == "Moderate"
    assert surety_level(0.59) == "Mixed / Conflicting Review"


def test_buying_guide_groups_by_category_when_product_is_missing():
    reviews = load_demo_reviews().drop(columns="product_name")
    bundle = train_and_evaluate(reviews)
    predictions = predict_reviews(bundle.model, reviews)

    guide = build_buying_guide(predictions, bundle.model)

    assert len(guide) == reviews["product_category"].nunique()
    assert guide["Product"].eq("All products").all()
    assert guide["Total Reviews"].sum() == len(reviews)
    assert guide["Customer Verdict"].isin(
        [VERDICT_RECOMMENDED, VERDICT_AVERAGE, VERDICT_AVOID]
    ).all()
    assert guide["Top Praised Features"].ne("—").all()
    assert guide["Top Complaints"].ne("—").all()


def test_buying_guide_handles_empty_prediction_data():
    reviews = load_demo_reviews()
    bundle = train_and_evaluate(reviews)

    guide = build_buying_guide(pd.DataFrame(), bundle.model)

    assert guide.empty
    assert "Customer Verdict" in guide.columns


def test_customer_batch_table_formats_model_confidence_as_percent():
    reviews = load_demo_reviews()
    bundle = train_and_evaluate(reviews)
    predictions = predict_reviews(bundle.model, reviews)
    guide = build_buying_guide(predictions, bundle.model)

    customer_table = customer_batch_table(predictions, guide)

    assert customer_table["Model surety"].str.fullmatch(r"\d+\.\d%").all()
    assert "confidence" not in customer_table.columns
    assert "Surety level" in customer_table.columns
