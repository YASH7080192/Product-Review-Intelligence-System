"""Cached application services shared by Streamlit pages."""

from __future__ import annotations

from io import BytesIO, StringIO
from typing import Any

import pandas as pd
import streamlit as st

from review_intelligence.data import load_demo_reviews, normalize_reviews, read_reviews_csv
from review_intelligence.insights import build_buying_guide
from review_intelligence.pipeline import ModelBundle, predict_reviews, train_and_evaluate
from review_intelligence.topics import discover_topics
from review_intelligence.transformer import load_transformer


@st.cache_data(max_entries=1, show_spinner=False)
def get_demo_reviews() -> pd.DataFrame:
    return load_demo_reviews()


@st.cache_data(max_entries=4, show_spinner=False)
def get_uploaded_reviews(csv_bytes: bytes) -> pd.DataFrame:
    return read_reviews_csv(BytesIO(csv_bytes))


@st.cache_resource(max_entries=4, show_spinner="Training review sentiment models...")
def get_model_bundle(dataset_csv: str) -> ModelBundle:
    return train_and_evaluate(pd.read_csv(StringIO(dataset_csv)))


@st.cache_data(max_entries=8, show_spinner="Discovering review topics...")
def get_topics(dataset_csv: str, topic_count: int) -> dict[str, Any]:
    return discover_topics(pd.read_csv(StringIO(dataset_csv)), topic_count)


@st.cache_data(max_entries=8, show_spinner=False)
def get_predictions(dataset_csv: str, training_csv: str) -> pd.DataFrame:
    reviews = normalize_reviews(pd.read_csv(StringIO(dataset_csv)))
    bundle = get_model_bundle(training_csv)
    return predict_reviews(bundle.model, reviews)


@st.cache_data(max_entries=8, show_spinner=False)
def get_buying_guide(dataset_csv: str, training_csv: str) -> pd.DataFrame:
    reviews = normalize_reviews(pd.read_csv(StringIO(dataset_csv)))
    bundle = get_model_bundle(training_csv)
    predictions = predict_reviews(bundle.model, reviews)
    return build_buying_guide(predictions, bundle.model)


@st.cache_resource(max_entries=1, show_spinner="Loading DistilBERT...")
def get_transformer() -> Any:
    return load_transformer()
