"""Optional pretrained DistilBERT sentiment inference."""

from __future__ import annotations

from typing import Any

from review_intelligence.data import clean_review_text


MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


def load_transformer() -> Any:
    """Load the optional Hugging Face model; first use may download model weights."""
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=MODEL_ID, truncation=True)


def predict_with_transformer(classifier: Any, review_text: str) -> dict[str, Any]:
    """Return a normalized DistilBERT sentiment label and confidence."""
    cleaned = clean_review_text(review_text)
    if not cleaned:
        raise ValueError("Enter a review containing at least one word.")
    result = classifier(cleaned, truncation=True, max_length=512)[0]
    label = str(result["label"]).strip().lower()
    return {
        "sentiment": "positive" if label in {"positive", "pos", "label_1"} else "negative",
        "confidence": float(result["score"]),
    }
