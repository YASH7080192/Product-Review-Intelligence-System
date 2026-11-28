from io import StringIO

import pandas as pd

from review_intelligence.data import clean_review_text, normalize_reviews, read_reviews_csv


def test_cleaning_removes_urls_markup_and_punctuation_but_keeps_negation():
    cleaned = clean_review_text("<p>NOT good!</p> See https://example.com")

    assert cleaned == "not good see"


def test_normalization_maps_aliases_drops_empty_rows_and_derives_rating_labels():
    frame = pd.DataFrame(
        {
            "reviewText": [" Great battery! ", " ", "The lid leaked."],
            "overall": [5, 4, 1],
            "category": ["Audio", "Audio", "Home"],
        }
    )

    result = normalize_reviews(frame)

    assert len(result) == 2
    assert result.loc[0, "review_text"] == "great battery"
    assert result["sentiment"].tolist() == ["positive", "negative"]
    assert result["product_category"].tolist() == ["Audio", "Home"]
    assert result["review_id"].is_unique


def test_three_star_rating_stays_neutral_and_upload_aliases_parse():
    result = read_reviews_csv(
        StringIO("review,stars\nComfortable fit,3\nBattery failed,1\n")
    )

    assert result["sentiment"].tolist() == ["neutral", "negative"]


def test_kaggle_style_clean_text_and_optional_metadata_are_safe():
    result = normalize_reviews(
        pd.DataFrame(
            {
                "clean_text": ["does not keep tea hot", None, "barely works"],
                "category": ["Kitchen", "Kitchen", None],
                "date": ["2025-01-01", "2025-01-02", "invalid"],
                "rating": [1, 5, None],
            }
        )
    )

    assert len(result) == 2
    assert result["review_text"].tolist() == ["does not keep tea hot", "barely works"]
    assert result["product_category"].tolist() == ["Kitchen", "Uncategorized"]
    assert result["product_name"].tolist() == ["Unknown product", "Unknown product"]
    assert result["sentiment"].iloc[0] == "negative"
    assert pd.isna(result["sentiment"].iloc[1])
