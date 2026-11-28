"""Customer-facing product verdicts and model-surety labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


_NEGATION_ONLY_TERMS = {"not", "no", "nor", "never", "hardly", "barely"}

VERDICT_RECOMMENDED = "Recommended (Best Buy)"
VERDICT_AVERAGE = "Average (Mixed Reviews)"
VERDICT_AVOID = "Avoid (High Complaints)"


def customer_verdict(positive_share: float) -> str:
    if positive_share >= 65:
        return VERDICT_RECOMMENDED
    if positive_share >= 45:
        return VERDICT_AVERAGE
    return VERDICT_AVOID


def surety_level(confidence: float) -> str:
    if confidence >= 0.80:
        return "High Surety"
    if confidence >= 0.60:
        return "Moderate"
    return "Mixed / Conflicting Review"


def _top_contributing_terms(
    texts: pd.Series,
    model: Pipeline,
    *,
    positive: bool,
    limit: int = 3,
) -> str:
    if texts.empty:
        return "—"

    vectorizer = model.named_steps["vectorizer"]
    classifier = model.named_steps["classifier"]
    matrix = vectorizer.transform(texts)
    weights = classifier.coef_[0]
    relevant_weights = np.maximum(weights, 0) if positive else np.minimum(weights, 0)
    contributions = np.asarray(matrix.multiply(relevant_weights).sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    indices = np.argsort(contributions)
    if positive:
        indices = indices[::-1]

    selected: list[str] = []
    for index in indices:
        if contributions[index] <= 0:
            break
        term = str(terms[index])
        if term in _NEGATION_ONLY_TERMS:
            continue
        if term not in selected:
            selected.append(term)
        if len(selected) == limit:
            break
    if not selected:
        frequencies = np.asarray(matrix.sum(axis=0)).ravel()
        frequent_indices = np.argsort(frequencies)[::-1]
        selected = [
            str(terms[index])
            for index in frequent_indices
            if frequencies[index] > 0 and str(terms[index]) not in _NEGATION_ONLY_TERMS
        ][:limit]
    return ", ".join(selected) if selected else "—"


def build_buying_guide(predictions: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """Aggregate model predictions and feature contributions by product/category."""
    if predictions.empty:
        return pd.DataFrame(
            columns=[
                "Product",
                "Category",
                "Total Reviews",
                "Positive %",
                "Negative %",
                "Top Praised Features",
                "Top Complaints",
                "Customer Verdict",
                "Verdict Key",
            ]
        )

    frame = predictions.copy()
    if "product_category" not in frame.columns:
        frame["product_category"] = "Uncategorized"
    frame["product_category"] = (
        frame["product_category"].fillna("Uncategorized").astype(str).replace("", "Uncategorized")
    )
    if "product_name" not in frame.columns:
        frame["product_name"] = "Unknown product"
    frame["product_name"] = (
        frame["product_name"].fillna("Unknown product").astype(str).replace("", "Unknown product")
    )
    if "clean_text" not in frame.columns:
        frame["clean_text"] = frame["review_text"].fillna("").astype(str)

    has_product = frame["product_name"].str.casefold().ne("unknown product").any()
    group_columns = ["product_category", "product_name"] if has_product else ["product_category"]
    rows: list[dict[str, object]] = []

    for keys, group in frame.groupby(group_columns, dropna=False, sort=True):
        if has_product:
            category, product = keys
            display_product = str(product)
        else:
            category = keys[0] if isinstance(keys, tuple) else keys
            display_product = "All products"

        sentiments = group["predicted_sentiment"].astype(str)
        count = len(group)
        positive_share = float(sentiments.eq("positive").mean() * 100)
        negative_share = float(sentiments.eq("negative").mean() * 100)
        verdict = customer_verdict(positive_share)
        rows.append(
            {
                "Product": display_product,
                "Category": str(category),
                "Total Reviews": count,
                "Positive %": positive_share,
                "Negative %": negative_share,
                "Top Praised Features": _top_contributing_terms(
                    group.loc[sentiments.eq("positive"), "clean_text"],
                    model,
                    positive=True,
                ),
                "Top Complaints": _top_contributing_terms(
                    group.loc[sentiments.eq("negative"), "clean_text"],
                    model,
                    positive=False,
                ),
                "Customer Verdict": verdict,
                "Verdict Key": verdict,
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["Positive %", "Total Reviews", "Product"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)


def add_customer_labels(predictions: pd.DataFrame, guide: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable confidence and product-level verdicts to batch predictions."""
    result = predictions.copy()
    result["confidence"] = pd.to_numeric(result["confidence"], errors="coerce").fillna(0.0)
    result["Surety Level"] = result["confidence"].map(surety_level)
    result["Confidence"] = result["confidence"].map(lambda value: f"{value:.1%}")

    if guide.empty:
        result["Customer Verdict"] = "Not available"
        return result

    if guide["Product"].eq("All products").all():
        verdicts = guide.set_index("Category")["Customer Verdict"].to_dict()
        result["Customer Verdict"] = result["product_category"].map(verdicts).fillna("Not available")
    else:
        verdicts = guide.set_index(["Product", "Category"])["Customer Verdict"].to_dict()
        keys = list(zip(result["product_name"].astype(str), result["product_category"].astype(str)))
        result["Customer Verdict"] = [
            verdicts.get(key, "Not available") for key in keys
        ]
    return result
