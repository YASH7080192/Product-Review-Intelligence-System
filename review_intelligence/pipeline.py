"""Classical sentiment baselines, evaluation, and review predictions."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from review_intelligence.data import clean_review_text


LABELS = ["negative", "positive"]
STOP_WORDS = sorted(ENGLISH_STOP_WORDS.difference({"not", "no", "nor", "never", "hardly", "barely"}))


@dataclass
class ModelBundle:
    model: Pipeline
    evaluation: dict[str, Any]
    comparison: pd.DataFrame
    training_rows: int


def _labeled_rows(reviews: pd.DataFrame) -> pd.DataFrame:
    labeled = reviews.loc[reviews["sentiment"].isin(LABELS)].copy()
    if labeled["sentiment"].nunique() != 2 or labeled["sentiment"].value_counts().min() < 2:
        raise ValueError(
            "Training needs at least two positive and two negative labeled reviews. "
            "Add sentiment labels or ratings of 1–2 and 4–5."
        )
    labeled["clean_text"] = labeled["review_text"].map(clean_review_text)
    labeled = labeled.loc[labeled["clean_text"].str.len() > 0].reset_index(drop=True)
    has_terms = any(
        len(token) > 1 and token not in STOP_WORDS
        for text in labeled["clean_text"]
        for token in text.split()
    )
    if not has_terms:
        raise ValueError("Labeled reviews contain no usable terms after text preprocessing.")
    return labeled


def _split_indices(labeled: pd.DataFrame, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(labeled))
    test_count = max(math.ceil(len(labeled) * test_size), len(LABELS))
    if len(labeled) - test_count < len(LABELS):
        raise ValueError("Not enough labeled reviews for a stratified train/test split.")
    return train_test_split(
        indices,
        test_size=test_count,
        random_state=42,
        stratify=labeled["sentiment"],
    )


def validate_training_reviews(reviews: pd.DataFrame, test_size: float = 0.25) -> int:
    """Validate labels, usable tokens, and holdout sizing before choosing training data."""
    labeled = _labeled_rows(reviews)
    _split_indices(labeled, test_size)
    analyzer = CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2)).build_analyzer()
    if not any(analyzer(text) for text in labeled["clean_text"]):
        raise ValueError("Labeled reviews contain no words the sentiment models can use.")
    return len(labeled)


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro")),
        "class_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS),
    }


def train_and_evaluate(reviews: pd.DataFrame, test_size: float = 0.25) -> ModelBundle:
    """Compare BoW + Naive Bayes with TF-IDF + Logistic Regression."""
    labeled = _labeled_rows(reviews)
    train_indices, test_indices = _split_indices(labeled, test_size)
    train = labeled.iloc[train_indices]
    test = labeled.iloc[test_indices]

    candidates = {
        "BoW + Multinomial Naive Bayes": Pipeline(
            [
                ("vectorizer", CountVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2))),
                ("classifier", MultinomialNB()),
            ]
        ),
        "TF-IDF + Logistic Regression": Pipeline(
            [
                ("vectorizer", TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2))),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
    }

    rows: list[dict[str, float | str]] = []
    errors: pd.DataFrame | None = None
    best_macro_f1 = -1.0
    y_test = test["sentiment"].astype(str)

    for name, candidate in candidates.items():
        candidate.fit(train["clean_text"], train["sentiment"])
        predictions = candidate.predict(test["clean_text"])
        metrics = _metrics(y_test, predictions)
        rows.append(
            {
                "model": name,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
            }
        )
        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            evaluation = metrics
            errors = test[["review_id", "review_text", "sentiment"]].copy()
            errors["predicted_sentiment"] = predictions
            errors = errors.loc[errors["sentiment"].to_numpy() != predictions].copy()

    final_model: Pipeline = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    final_model.fit(labeled["clean_text"], labeled["sentiment"])
    return ModelBundle(
        model=final_model,
        evaluation={
            **evaluation,
            "test_rows": len(test),
            "errors": errors if errors is not None else pd.DataFrame(),
            "test_reviews": test[["review_id", "review_text", "sentiment"]].reset_index(drop=True),
            "best_model": next(row["model"] for row in rows if row["macro_f1"] == best_macro_f1),
        },
        comparison=pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True),
        training_rows=len(labeled),
    )


def predict_reviews(model: Pipeline, reviews: pd.DataFrame) -> pd.DataFrame:
    """Predict sentiment and model confidence for each review."""
    result = reviews.copy()
    result["clean_text"] = result["review_text"].map(clean_review_text)
    result["predicted_sentiment"] = model.predict(result["clean_text"])
    probabilities = model.predict_proba(result["clean_text"])
    result["confidence"] = probabilities.max(axis=1)
    return result


def predict_one(model: Pipeline, review_text: str) -> dict[str, Any]:
    """Predict one new review."""
    cleaned = clean_review_text(review_text)
    if not cleaned:
        raise ValueError("Enter a review containing at least one word.")
    probabilities = model.predict_proba([cleaned])[0]
    classes = model.named_steps["classifier"].classes_
    position = int(np.argmax(probabilities))
    vector = model.named_steps["vectorizer"].transform([cleaned])
    return {
        "sentiment": str(classes[position]),
        "confidence": float(probabilities[position]),
        "probabilities": {str(label): float(score) for label, score in zip(classes, probabilities)},
        "known_feature_count": int(vector.nnz),
    }


def explain_review(model: Pipeline, review_text: str, limit: int = 3) -> dict[str, Any]:
    """Rank known review n-grams by their TF-IDF contribution to each class."""
    cleaned = clean_review_text(review_text)
    if not cleaned:
        raise ValueError("Enter a review containing at least one word.")

    vectorizer = model.named_steps["vectorizer"]
    classifier = model.named_steps["classifier"]
    vector = vectorizer.transform([cleaned])
    terms = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    feature_values = vector.tocoo()
    contributions = [
        (terms[index], float(value * weights[index]))
        for index, value in zip(feature_values.col, feature_values.data)
    ]
    positive = sorted(
        ((term, score) for term, score in contributions if score > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    negative = sorted(
        ((term, abs(score)) for term, score in contributions if score < 0),
        key=lambda item: item[1],
        reverse=True,
    )
    return {
        "positive_features": positive[:limit],
        "negative_features": negative[:limit],
        "known_feature_count": int(vector.nnz),
    }


def top_tfidf_features(model: Pipeline, limit: int = 12) -> pd.DataFrame:
    """Return strongest positive and negative logistic-regression terms."""
    vectorizer = model.named_steps["vectorizer"]
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return pd.DataFrame(columns=["sentiment", "term", "weight"])
    terms = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    negative_indices = np.argsort(weights)[:limit]
    positive_indices = np.argsort(weights)[-limit:][::-1]
    rows = [
        {"sentiment": label, "term": terms[index], "weight": float(weights[index])}
        for label, indices in (
            ("negative", negative_indices),
            ("positive", positive_indices),
        )
        for index in indices
    ]
    return pd.DataFrame(rows)
