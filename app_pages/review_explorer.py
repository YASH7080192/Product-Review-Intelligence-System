"""Single-review and batch review analysis."""

import streamlit as st

from review_intelligence.pipeline import explain_review, predict_one
from review_intelligence.service import (
    get_buying_guide,
    get_model_bundle,
    get_predictions,
    get_transformer,
)
from review_intelligence.transformer import predict_with_transformer
from review_intelligence.ui import render_buying_guide, render_customer_batch_table


reviews = st.session_state["reviews"]
training_reviews = st.session_state["training_reviews"]
dataset_csv = reviews.to_csv(index=False)
training_csv = training_reviews.to_csv(index=False)
bundle = get_model_bundle(training_csv)

st.title("Review explorer")
st.caption("Classify a new review or download sentiment predictions for your review file.")

mode = st.segmented_control(
    "Analysis mode",
    options=["Single review", "Analyze current dataset"],
    default="Single review",
)

if mode == "Single review":
    with st.form("single-review-form"):
        review_text = st.text_area(
            "Product review",
            placeholder="Example: The battery lasts all day, but the headphones are uncomfortable.",
            height=130,
        )
        submitted = st.form_submit_button("Analyze review", type="primary")

    if submitted:
        try:
            result = predict_one(bundle.model, review_text)
            explanation = explain_review(bundle.model, review_text)
        except ValueError as error:
            st.error(str(error))
        else:
            predicted_sentiment = result["sentiment"]
            confidence = result["confidence"]
            positive_features = explanation["positive_features"]
            negative_features = explanation["negative_features"]
            if explanation["known_feature_count"] == 0:
                plain_english = (
                    "No familiar review phrases were found in the training data. "
                    "Treat this model score with caution."
                )
            elif confidence >= 0.80 and predicted_sentiment == "positive":
                plain_english = "Strong positive sentiment based on the phrases in this review."
            elif confidence >= 0.80 and predicted_sentiment == "negative":
                plain_english = "Strong negative sentiment based on the phrases in this review."
            elif confidence < 0.60 or (positive_features and negative_features):
                plain_english = (
                    "Mixed signals detected — this review contains both positive and negative "
                    "phrases, or the model is unsure."
                )
            else:
                plain_english = (
                    f"Moderate {predicted_sentiment} sentiment. Check the review context "
                    "before making a decision."
                )

            verdict_class = "positive" if predicted_sentiment == "positive" else "negative"
            verdict_title = "POSITIVE" if predicted_sentiment == "positive" else "NEGATIVE"
            feature_confidence = max(0, min(100, round(confidence * 100)))
            progress_color = "#10B981" if predicted_sentiment == "positive" else "#EF4444"
            st.markdown(
                f"""
                <section class="verdict-card {verdict_class}">
                  <div class="verdict-card-label">REVIEW SENTIMENT · {confidence:.1%} MODEL SURETY</div>
                  <div class="verdict-card-value">{verdict_title}</div>
                  <div class="verdict-card-explanation">{plain_english}</div>
                  <div style="height:10px;margin-top:16px;background:#E2E8F0;border-radius:999px;overflow:hidden"
                       role="progressbar" aria-label="Model surety" aria-valuenow="{feature_confidence}"
                       aria-valuemin="0" aria-valuemax="100">
                    <div style="width:{feature_confidence}%;height:100%;background:{progress_color};border-radius:999px"></div>
                  </div>
                </section>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Phrases influencing this prediction**")
            positive_text = " ".join(
                f'<span class="feature-chip positive">{term}</span>'
                for term, _ in positive_features
            ) or '<span class="feature-chip">No strong positive phrase found</span>'
            negative_text = " ".join(
                f'<span class="feature-chip negative">{term}</span>'
                for term, _ in negative_features
            ) or '<span class="feature-chip">No strong negative phrase found</span>'
            positive_column, negative_column = st.columns(2)
            with positive_column:
                st.markdown("Positive signals")
                st.markdown(positive_text, unsafe_allow_html=True)
            with negative_column:
                st.markdown("Negative signals")
                st.markdown(negative_text, unsafe_allow_html=True)

            if st.checkbox(
                "Also score with DistilBERT (optional; first use downloads model weights)",
                key="compare_single_transformer",
            ):
                try:
                    transformer = get_transformer()
                    advanced_result = predict_with_transformer(transformer, review_text)
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    st.error(
                        "DistilBERT could not be loaded or run. Install "
                        "`requirements-transformer.txt` and check model-download access. "
                        f"Details: {error}"
                    )
                else:
                    st.metric(
                        "DistilBERT sentiment",
                        advanced_result["sentiment"].capitalize(),
                        f"{advanced_result['confidence']:.1%} confidence",
                    )
                    st.caption(
                        "DistilBERT is pretrained on general English sentiment; "
                        "it may not match the product-review model."
                    )
else:
    predictions = get_predictions(dataset_csv, training_csv)
    guide = get_buying_guide(dataset_csv, training_csv)
    st.subheader("Customer Buying Guide (Product-Wise Verdict)")
    render_buying_guide(guide, chart_key="explorer_product_ranking")
    st.subheader("Customer-friendly review insights")
    render_customer_batch_table(predictions, guide)
