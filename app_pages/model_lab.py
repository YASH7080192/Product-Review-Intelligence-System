"""Baseline comparison, evaluation metrics, topics, and error analysis."""

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score

from review_intelligence.pipeline import top_tfidf_features
from review_intelligence.service import get_model_bundle, get_topics, get_transformer
from review_intelligence.transformer import predict_with_transformer


reviews = st.session_state["reviews"]
training_reviews = st.session_state["training_reviews"]
training_csv = training_reviews.to_csv(index=False)
review_csv = reviews.to_csv(index=False)
bundle = get_model_bundle(training_csv)
evaluation = bundle.evaluation

st.title("Model lab")
st.caption(
    f"Stratified 75/25 train/test split (random seed 42); "
    f"{bundle.training_rows:,} labeled reviews available."
)

st.subheader("Classical model comparison")
st.dataframe(bundle.comparison, hide_index=True)
st.bar_chart(bundle.comparison.set_index("model")[["accuracy", "macro_f1"]])
st.caption(
    "BoW means bag-of-words term counts. TF-IDF down-weights words that appear in many reviews. "
    "The review explorer uses TF-IDF + Logistic Regression refit on all labeled rows."
)

metric_columns = st.columns(3)
metric_columns[0].metric("Holdout accuracy", f"{evaluation['accuracy']:.1%}")
metric_columns[1].metric("Holdout macro F1", f"{evaluation['macro_f1']:.1%}")
metric_columns[2].metric("Holdout reviews", f"{evaluation['test_rows']:,}")
st.caption(f"Best holdout model: {evaluation['best_model']}")

confusion = pd.DataFrame(
    evaluation["confusion_matrix"],
    index=["Actual negative", "Actual positive"],
    columns=["Predicted negative", "Predicted positive"],
)
st.subheader("Holdout confusion matrix")
st.dataframe(confusion)
class_scores = {
    label: evaluation["class_report"][label] for label in ("negative", "positive")
}
st.dataframe(
    pd.DataFrame.from_dict(class_scores, orient="index"),
    hide_index=False,
)

with st.expander("Inspect misclassified holdout reviews"):
    errors = evaluation["errors"]
    if errors.empty:
        st.success("No holdout errors for the selected classical model.")
    else:
        st.dataframe(errors, hide_index=True)
        st.caption(
            "Small demo datasets can make individual examples disproportionately influential. "
            "Sarcasm, mixed opinions, and product-specific vocabulary are likely failure cases."
        )

st.subheader("TF-IDF terms learned by the sentiment model")
st.dataframe(top_tfidf_features(bundle.model), hide_index=True)

st.subheader("Unsupervised topic discovery")
topic_count = st.slider("Number of review topics", min_value=2, max_value=6, value=4)
try:
    topics = get_topics(review_csv, topic_count)
except ValueError as error:
    st.info(f"Topic analysis is unavailable: {error}")
else:
    st.dataframe(topics["topics"], hide_index=True)
    st.bar_chart(topics["topics"].set_index("topic")["review_count"])

st.subheader("Optional transformer comparison")
st.caption(
    "DistilBERT uses a pretrained SST-2 checkpoint. It is an additional reference model, "
    "not fine-tuned on this product-review dataset."
)
if st.checkbox(
    "Evaluate DistilBERT on the same held-out reviews (downloads model weights if needed)",
    key="evaluate_transformer",
):
    test_reviews = evaluation["test_reviews"]
    try:
        transformer = get_transformer()
        predictions = [
            predict_with_transformer(transformer, text)["sentiment"]
            for text in test_reviews["review_text"]
        ]
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        st.error(
            "DistilBERT could not be loaded or run. Install `requirements-transformer.txt` "
            f"and check model-download access. Details: {error}"
        )
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "model": "DistilBERT (pretrained)",
                        "accuracy": accuracy_score(test_reviews["sentiment"], predictions),
                        "macro_f1": f1_score(
                            test_reviews["sentiment"],
                            predictions,
                            labels=["negative", "positive"],
                            average="macro",
                        ),
                    }
                ]
            ),
            hide_index=True,
        )
        st.caption(
            "Compare this result with the classical baselines above. A pretrained transformer "
            "is not automatically better, especially when its training domain differs."
        )
