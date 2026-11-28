"""Unsupervised product-review topic discovery with NMF."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from review_intelligence.pipeline import STOP_WORDS


def discover_topics(reviews: pd.DataFrame, topic_count: int = 4) -> dict[str, Any]:
    """Fit NMF topics and assign every non-empty review to its strongest topic."""
    texts = reviews["review_text"].dropna().astype(str)
    texts = texts.loc[texts.str.strip().str.len() > 0]
    if len(texts) < 3:
        raise ValueError("Topic discovery needs at least three non-empty reviews.")
    has_terms = any(
        len(token) > 1 and token not in STOP_WORDS
        for text in texts.map(str.lower)
        for token in text.split()
    )
    if not has_terms:
        raise ValueError("Reviews contain no useful terms after text preprocessing.")

    vectorizer = TfidfVectorizer(
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        max_features=5000,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(texts)
    if matrix.shape[1] < 2:
        raise ValueError("Reviews need more distinct words to discover useful topics.")

    component_count = min(max(int(topic_count), 2), 6, len(texts), matrix.shape[1])
    model = NMF(
        n_components=component_count,
        init="nndsvda",
        random_state=42,
        max_iter=400,
    )
    document_topics = model.fit_transform(matrix)
    vocabulary = vectorizer.get_feature_names_out()
    topic_rows: list[dict[str, Any]] = []
    topic_names: dict[int, str] = {}

    for index, weights in enumerate(model.components_):
        top_terms = [vocabulary[position] for position in weights.argsort()[-6:][::-1]]
        topic_name = " · ".join(top_terms[:3])
        topic_names[index] = topic_name
        topic_rows.append(
            {
                "topic_id": index + 1,
                "topic": topic_name,
                "keywords": ", ".join(top_terms),
                "review_count": 0,
            }
        )

    assignments = document_topics.argmax(axis=1)
    assigned = pd.DataFrame(
        {
            "review_index": texts.index,
            "topic_id": assignments + 1,
            "topic": [topic_names[index] for index in assignments],
        }
    )
    counts = assigned["topic_id"].value_counts()
    for row in topic_rows:
        row["review_count"] = int(counts.get(row["topic_id"], 0))

    return {
        "topics": pd.DataFrame(topic_rows).sort_values("review_count", ascending=False),
        "assignments": assigned,
        "review_count": len(texts),
    }
