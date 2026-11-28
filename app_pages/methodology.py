"""Project problem definition, data notes, architecture, and limitations."""

import streamlit as st

from review_intelligence.data import load_demo_reviews


reviews = load_demo_reviews()
st.title("Project methodology")

st.subheader("Problem definition")
st.write(
    "E-commerce teams receive large volumes of free-text product reviews. This application "
    "classifies review sentiment, discovers recurring review themes, and surfaces changes "
    "over time so analysts can investigate product strengths and issues."
)
st.write(
    "**Users:** product managers, customer-experience analysts, and e-commerce teams. "
    "**Input:** review text, with optional rating, product, category, and date columns. "
    "**Output:** sentiment labels and confidence, dominant topics, evaluation metrics, "
    "review trends, and downloadable predictions."
)

st.subheader("Dataset and provenance")
st.write(
    f"The bundled demonstration dataset contains {len(reviews)} hand-curated example reviews "
    "across three product categories. It is designed to make the application runnable without "
    "network access; it is not scraped, not a representative customer sample, and must not be "
    "used to make claims about real-world model performance."
)
st.write(
    "For an empirical study, upload a properly licensed public review dataset such as the "
    "[UCSD Amazon Reviews collection](https://cseweb.ucsd.edu/~jmcauley/datasets.html). "
    "Keep train/test separation, document the selected subset and license, and avoid sending "
    "private customer reviews to third-party services."
)
st.dataframe(
    [
        {"column": "review_id", "description": "Review identifier"},
        {"column": "product_category", "description": "Product category or group"},
        {"column": "product_name", "description": "Product or item name"},
        {"column": "review_text", "description": "Review body; required input"},
        {"column": "rating", "description": "Optional numeric rating; 4–5 positive, 1–2 negative"},
        {"column": "sentiment", "description": "Optional positive/negative label; 3-star is neutral"},
        {"column": "review_date", "description": "Optional date used for monthly trend charts"},
    ],
    hide_index=True,
)

st.subheader("Preprocessing and representations")
st.markdown(
    """
1. Map common column names (for example `reviewText`, `overall`, `stars`) to the project schema.
2. Remove markup and URLs, lowercase text, normalize punctuation and whitespace, and drop empty reviews.
3. Use English stop words but retain negation terms (`not`, `no`, `nor`, `never`) because they can reverse sentiment.
4. Compare bag-of-words counts with TF-IDF unigram/bigram features. No stemming or lemmatization is applied.
5. Discover themes with TF-IDF and non-negative matrix factorization (NMF).
"""
)

st.subheader("Modeling and evaluation")
st.markdown(
    """
- **Classical baselines:** CountVectorizer + Multinomial Naive Bayes and TF-IDF + Logistic Regression.
- **Evaluation:** stratified 75/25 holdout, fixed random seed, accuracy, macro F1, per-class scores, and confusion matrix.
- **Error analysis:** inspect misclassified held-out reviews and consider ambiguity, sarcasm, mixed sentiment, and sample size.
- **Transformer extension:** optional pretrained DistilBERT sentiment inference; it is not fine-tuned on the uploaded reviews.
- **Topic analysis:** assign each review to the strongest NMF topic and show representative keywords and counts.
"""
)

st.subheader("Customer verdicts and model surety")
st.markdown(
    """
- A product is **Recommended (Best Buy)** when at least 65% of its analyzed reviews are predicted positive.
- A product is **Average (Mixed Reviews)** when 45–64.9% are predicted positive.
- A product is **Avoid (High Complaints)** when under 45% are predicted positive.
- Per-review surety is High at 80%+, Moderate at 60–79.9%, and Mixed / Conflicting below 60%.

These are configurable product-summary cutoffs and uncalibrated model scores, not verified ratings,
guarantees, or proof that a review literally contains both praise and complaints.
"""
)

st.subheader("Architecture")
st.code(
    "CSV / new review\n"
    "  -> schema normalization and text cleaning\n"
    "  -> CountVectorizer + Naive Bayes baseline\n"
    "  -> TF-IDF + Logistic Regression\n"
    "  -> NMF topics + optional pretrained DistilBERT\n"
    "  -> holdout metrics, confusion matrix, and error analysis\n"
    "  -> Streamlit dashboard, review explorer, and CSV export",
    language="text",
)

st.subheader("Limitations and responsible use")
st.markdown(
    """
- The bundled examples are small and hand-curated; their scores are not evidence of production accuracy.
- Sentiment models can miss sarcasm, context, mixed opinions, multilingual text, and domain-specific meaning.
- NMF topics are statistical word groupings, not verified root causes; review them with a human.
- Ratings are converted to binary labels only for 1–2 stars and 4–5 stars; 3-star reviews stay neutral and are excluded from binary training.
- Prediction confidence is a model score, not a calibrated probability or guarantee.
- Remove personal information and confirm dataset usage rights before analyzing or sharing review data.
"""
)
