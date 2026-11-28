"""Review sentiment, product issues, and trend dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st

from review_intelligence.service import (
    get_buying_guide,
    get_model_bundle,
    get_predictions,
    get_topics,
)
from review_intelligence.ui import customer_batch_table, render_buying_guide


reviews = st.session_state["reviews"]
training_reviews = st.session_state["training_reviews"]
dataset_csv = reviews.to_csv(index=False)
training_csv = training_reviews.to_csv(index=False)
bundle = get_model_bundle(training_csv)
predictions = get_predictions(dataset_csv, training_csv)
buying_guide = get_buying_guide(dataset_csv, training_csv)

st.title("Overview")
st.caption(
    "What customers think, what matters, and how opinions change over time."
)

sentiment_counts = predictions["predicted_sentiment"].value_counts()
positive_count = int(sentiment_counts.get("positive", 0))
negative_count = int(sentiment_counts.get("negative", 0))
average_rating = reviews["rating"].mean()

with st.container(horizontal=True):
    st.metric("Reviews analyzed", f"{len(reviews):,}", border=True)
    st.metric("Positive reviews", f"{positive_count:,}", border=True)
    st.metric("Negative reviews", f"{negative_count:,}", border=True)
    st.metric(
        "Average rating",
        f"{average_rating:.2f} / 5" if pd.notna(average_rating) else "Not provided",
        border=True,
    )

st.subheader("Customer Buying Guide (Product-Wise Verdict)")
render_buying_guide(buying_guide, chart_key="overview_product_ranking")

st.caption(
    f"Prediction model trained on {bundle.training_rows:,} labeled reviews from "
    f"{st.session_state['training_source']}. "
    "Predicted sentiment is not a substitute for human review."
)

sentiment_chart, category_chart = st.columns(2)
with sentiment_chart:
    with st.container(border=True):
        st.subheader("Predicted sentiment")
        chart_data = (
            predictions["predicted_sentiment"]
            .value_counts()
            .rename_axis("sentiment")
            .reset_index(name="reviews")
        )
        sentiment_figure = px.bar(
            chart_data,
            x="sentiment",
            y="reviews",
            color="sentiment",
            color_discrete_map={"positive": "#10B981", "negative": "#EF4444"},
            labels={"sentiment": "Predicted sentiment", "reviews": "Reviews"},
        )
        sentiment_figure.update_layout(
            showlegend=False,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#334155",
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
            xaxis={"type": "category"},
            yaxis={"gridcolor": "#E2E8F0"},
        )
        st.plotly_chart(sentiment_figure, width="stretch", key="overview_sentiment_chart")

with category_chart:
    with st.container(border=True):
        st.subheader("Reviews by product category")
        category_data = (
            predictions.groupby(["product_category", "predicted_sentiment"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
            .melt(
                id_vars="product_category",
                var_name="predicted_sentiment",
                value_name="reviews",
            )
        )
        category_figure = px.bar(
            category_data,
            x="product_category",
            y="reviews",
            color="predicted_sentiment",
            color_discrete_map={"positive": "#10B981", "negative": "#EF4444"},
            labels={"product_category": "Category", "value": "Reviews"},
            barmode="stack",
        )
        category_figure.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#334155",
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
            yaxis={"gridcolor": "#E2E8F0"},
        )
        st.plotly_chart(category_figure, width="stretch", key="overview_category_chart")

trend_data = predictions.dropna(subset=["review_date"]).copy()
if not trend_data.empty:
    trend_data["month"] = trend_data["review_date"].dt.to_period("M").astype(str)
    monthly = (
        trend_data.groupby(["month", "predicted_sentiment"])
        .size()
        .rename("reviews")
        .reset_index()
        .sort_values("month")
    )
    with st.container(border=True):
        st.subheader("Review trends over time")
        trend_figure = px.line(
            monthly,
            x="month",
            y="reviews",
            color="predicted_sentiment",
            markers=True,
            color_discrete_map={"positive": "#10B981", "negative": "#EF4444"},
            labels={"month": "Month", "reviews": "Reviews", "predicted_sentiment": "Sentiment"},
        )
        trend_figure.update_layout(
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font_color="#334155",
            margin={"l": 8, "r": 8, "t": 12, "b": 8},
            xaxis={"type": "category"},
            yaxis={"gridcolor": "#E2E8F0"},
        )
        st.plotly_chart(trend_figure, width="stretch", key="overview_review_trends")
else:
    st.info("Add a date or timestamp column to your CSV to see review trends.")

st.subheader("Dominant product themes")
st.caption("Themes are discovered from review text using TF-IDF and non-negative matrix factorization.")
try:
    topics = get_topics(dataset_csv, 4)
except ValueError as error:
    st.info(f"Topic analysis is unavailable: {error}")
else:
    st.dataframe(topics["topics"], hide_index=True)

with st.expander("Recent review predictions"):
    st.dataframe(customer_batch_table(predictions, buying_guide).head(10), hide_index=True)
