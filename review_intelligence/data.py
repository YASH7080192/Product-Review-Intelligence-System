"""Dataset loading and review-column normalization."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
import re
from typing import BinaryIO

import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.csv"

_COLUMN_ALIASES = {
    "review_text": (
        "review_text",
        "clean_text",
        "reviewtext",
        "review_body",
        "review_description",
        "review",
        "text",
        "content",
        "body",
    ),
    "rating": ("rating", "overall", "stars", "score"),
    "sentiment": ("sentiment", "label", "polarity"),
    "review_date": ("review_date", "date", "timestamp", "time"),
    "product_category": ("product_category", "category", "product_type"),
    "product_name": ("product_name", "product", "item", "product_id", "asin"),
    "review_id": ("review_id", "id"),
}

_POSITIVE_LABELS = {"positive", "pos", "good", "1"}
_NEGATIVE_LABELS = {"negative", "neg", "bad", "0"}
_NEUTRAL_LABELS = {"neutral", "mixed", "3"}


def clean_review_text(value: object) -> str:
    """Normalize markup, URLs, punctuation, and whitespace without removing negation."""
    if pd.isna(value):
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def normalize_reviews(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common review CSV schemas onto the app's canonical columns."""
    if frame.empty:
        raise ValueError("The uploaded CSV has no rows.")

    normalized_columns = {
        column: re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        for column in frame.columns
    }
    renamed: dict[object, str] = {}
    selected_columns: set[object] = set()
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            match = next(
                (
                    column
                    for column, normalized in normalized_columns.items()
                    if normalized == alias and column not in selected_columns
                ),
                None,
            )
            if match is not None:
                renamed[match] = canonical
                selected_columns.add(match)
                break

    result = frame.rename(columns=renamed).copy()
    if "review_text" not in result.columns:
        raise ValueError(
            "A review-text column is required. Use one of: review_text, reviewText, review, text."
        )

    for column, default in (
        ("product_category", "Uncategorized"),
        ("product_name", "Unknown product"),
        ("review_date", pd.NaT),
        ("rating", pd.NA),
        ("sentiment", pd.NA),
    ):
        if column not in result.columns:
            result[column] = default

    result["review_text"] = result["review_text"].map(clean_review_text)
    result = result.loc[result["review_text"].str.len() > 0].copy()
    if result.empty:
        raise ValueError("No non-empty review text was found in the CSV.")
    result["product_category"] = (
        result["product_category"].fillna("Uncategorized").astype(str).str.strip()
    )
    result["product_category"] = result["product_category"].replace("", "Uncategorized")
    result["product_name"] = (
        result["product_name"].fillna("Unknown product").astype(str).str.strip()
    )
    result["product_name"] = result["product_name"].replace("", "Unknown product")
    result["rating"] = pd.to_numeric(result["rating"], errors="coerce")
    result["review_date"] = pd.to_datetime(result["review_date"], errors="coerce", utc=True)
    result["review_date"] = result["review_date"].dt.tz_convert(None)

    sentiment = result["sentiment"].astype("string").str.strip().str.lower()
    result["sentiment"] = sentiment.map(
        lambda value: (
            "positive"
            if value in _POSITIVE_LABELS
            else "negative"
            if value in _NEGATIVE_LABELS
            else "neutral"
            if value in _NEUTRAL_LABELS
            else pd.NA
        )
    ).astype("string")

    missing_sentiment = result["sentiment"].isna() & result["rating"].notna()
    result.loc[missing_sentiment & (result["rating"] >= 4), "sentiment"] = "positive"
    result.loc[missing_sentiment & (result["rating"] <= 2), "sentiment"] = "negative"
    result.loc[missing_sentiment & (result["rating"] == 3), "sentiment"] = "neutral"

    if "review_id" not in result.columns:
        result.insert(0, "review_id", [f"R{index:05d}" for index in range(1, len(result) + 1)])
    else:
        result["review_id"] = result["review_id"].fillna("").astype(str)
        missing_ids = result["review_id"].str.strip().eq("")
        result.loc[missing_ids, "review_id"] = [
            f"R{index:05d}" for index in range(1, int(missing_ids.sum()) + 1)
        ]

    return result.reset_index(drop=True)


def load_demo_reviews() -> pd.DataFrame:
    """Load the small, hand-curated demo dataset bundled with the project."""
    return normalize_reviews(pd.read_csv(DATA_PATH))


def read_reviews_csv(uploaded_file: BinaryIO) -> pd.DataFrame:
    """Read and normalize an uploaded CSV file."""
    uploaded_file.seek(0)
    content = uploaded_file.read()
    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")
    return normalize_reviews(pd.read_csv(StringIO(content)))
