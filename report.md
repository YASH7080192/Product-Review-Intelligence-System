# Product Review Intelligence System — Capstone Report

## 1. Abstract

This project demonstrates an end-to-end natural language processing workflow for turning e-commerce product reviews into sentiment predictions, recurring themes, and review trends. It provides a Streamlit interface for reviewing an included demonstration dataset, uploading a CSV, scoring new text, inspecting model results, and exporting batch predictions. The supervised baselines are CountVectorizer with Multinomial Naive Bayes and TF-IDF with Logistic Regression. Unsupervised themes are discovered with non-negative matrix factorization (NMF). A pretrained DistilBERT SST-2 model can optionally be used as a comparison.

## 2. Problem definition

Product teams need a practical way to summarize large volumes of customer feedback. The system targets product managers and customer-experience analysts. It accepts a review body and optional rating, product, category, and date. It returns a positive/negative prediction and confidence, topic keywords, category and time summaries, and an auditable evaluation view.

## 3. Dataset

The included `data/sample_reviews.csv` has 60 hand-curated demonstration records: 30 positive and 30 negative reviews covering wireless headphones, an insulated travel mug, and face moisturizer. Each record includes a review ID, category, product, review text, 1–5 rating, sentiment, and date. These examples are authored for an offline demo; they are not genuine consumer feedback, not representative, and not suitable for claims about real-world performance.

For a real evaluation, the project recommends choosing a documented, properly licensed subset from the [UCSD Amazon Reviews collection](https://cseweb.ucsd.edu/~jmcauley/datasets.html). Record the selected categories, number of rows, label mapping, license, and any filtering performed. Keep the final test set unseen during fitting and model selection.

### Data dictionary

| Field | Type | Description |
|---|---|---|
| `review_id` | string | Review identifier |
| `product_category` | string | Product category |
| `product_name` | string | Product name |
| `review_text` | string | Review body; required input |
| `rating` | number | Rating where 1 is low and 5 is high |
| `sentiment` | categorical | `positive` or `negative`; 3-star reviews are neutral |
| `review_date` | date | Review date for trend summaries |

## 4. Architecture and implementation

```text
Review CSV or new text
  -> normalize schema, text, dates, and optional rating labels
  -> BoW counts + Multinomial Naive Bayes
  -> TF-IDF unigram/bigram features + Logistic Regression
  -> TF-IDF + NMF topic assignments
  -> optional pretrained DistilBERT comparison
  -> stratified evaluation, confusion matrix, and error inspection
  -> Streamlit dashboard, prediction view, CSV download
```

The Streamlit app is organized into Overview, Review explorer, Model lab, and Methodology pages. Shared data/model operations are cached. Uploaded columns such as `reviewText`, `overall`, `stars`, `label`, and `category` map to canonical field names.

## 5. Preprocessing and representations

Text is lowercased; HTML tags and URLs are removed; punctuation and repeated whitespace are normalized; empty review rows are discarded. English stop words are removed while `not`, `no`, `nor`, and `never` are retained because negation can change sentiment. No stemming or lemmatization is performed. Two classical representations are compared: bag-of-words term counts and TF-IDF-weighted unigram/bigram features.

## 6. Models

1. **CountVectorizer + Multinomial Naive Bayes:** a classical bag-of-words baseline.
2. **TF-IDF + Logistic Regression:** a weighted-feature baseline with balanced class weights.
3. **NMF topic model:** unsupervised topic components over TF-IDF review vectors.
4. **Optional DistilBERT:** pretrained SST-2 English sentiment checkpoint. The checkpoint is not fine-tuned on product reviews; it is included only as a transparent reference and requires an optional package install and model download.

Ratings of 1–2 map to negative and 4–5 to positive. Three-star reviews remain neutral and are excluded from binary model training. The app also accepts explicit positive/negative labels.

## 7. Evaluation plan and results

Eligible labeled reviews are split once using a stratified 75/25 split with `random_state=42`. Both classical candidates use the same held-out rows. Accuracy, macro F1, per-class precision/recall/F1, and a confusion matrix are displayed in **Model lab**. The app exposes the selected model's holdout errors for qualitative analysis. After evaluation, TF-IDF + Logistic Regression is refit on all eligible labels for new-review inference.

The bundled examples are intentionally small and hand-crafted. Their exact metrics are generated from the shipped code in the Model lab and are a software demonstration only—not a reliable estimate of performance on real customer reviews. For the capstone presentation, replace or supplement this section with metrics from a representative public dataset and record dataset size, class balance, split, and model version.

### Bundled demo run

With the included 60-row demo set and fixed seed, both classical baselines score **40.0% accuracy** and **0.286 macro F1** on the 15-row holdout. The selected holdout confusion matrix (actual rows: negative, positive; predicted columns: negative, positive) is:

|  | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 0 | 8 |
| Actual positive | 1 | 6 |

This weak result is intentionally reported rather than hidden: the tiny hand-authored corpus does not support robust generalization, and many test phrases are not represented in training. It is a reason to run the evaluation on a larger licensed dataset before presenting model-quality claims, not evidence that the models are suitable for production.

### Error analysis

Inspect the misclassified holdout rows in the Model lab. Likely failure modes include:

- mixed reviews that praise one feature but criticize another;
- sarcasm, subtle negation, or statements whose sentiment depends on context;
- product-specific terms that the small training corpus does not cover;
- a sentiment label inferred from an imperfect star-rating proxy;
- duplicate or near-duplicate reviews crossing the split in a larger uploaded dataset.

The included dataset is small and curated, so individual examples can have a disproportionate effect on both metrics and errors.

## 8. Visualizations and interface

- Sentiment and category-level review counts.
- Monthly review trend chart when dates are present.
- NMF topic keywords and topic-assignment counts.
- Product-wise buying guide with positive/negative shares, top Logistic Regression feature contributions, verdict badges, and a ranked horizontal chart.
- Holdout model comparison, per-class scores, and confusion matrix.
- Misclassification table and influential TF-IDF terms.
- Explainable single-review prediction, surety labels, filtered batch results, and customer-friendly CSV export.

## 9. Limitations and responsible use

The default examples are synthetic and not representative. A simple binary model cannot reliably capture sarcasm, mixed sentiment, multilingual text, or domain-specific context. Confidence scores are not calibrated probabilities. Topic labels are keyword summaries and need human interpretation. DistilBERT is trained on a different domain and does not guarantee better performance. Remove personal data, confirm dataset licensing, and validate on a representative unseen set before using results for decisions.

The buying-guide labels use explicit review-share thresholds (65% and 45%) to provide a quick customer-facing summary. Per-review surety labels use model confidence thresholds (80% and 60%). Neither is a guarantee of product quality or calibrated confidence.

## 10. Reproduction

Follow the Windows setup instructions in [README.md](README.md), run `streamlit run streamlit_app.py`, open Model lab, and inspect the fixed-seed evaluation. For automated checks, install `requirements-dev.txt` and run `python -m pytest`.

## 11. References

- ETMMTI303 Capstone Project Guidelines, K.R. Mangalam University, “Product Review Intelligence System.”
- [UCSD Amazon Reviews collection](https://cseweb.ucsd.edu/~jmcauley/datasets.html).
- [DistilBERT SST-2 model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).
- [scikit-learn feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html), [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html), [Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), and [NMF](https://scikit-learn.org/stable/modules/decomposition.html#nmf).
