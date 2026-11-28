# Product Review Intelligence System

An end-to-end NLP capstone project for analyzing e-commerce product reviews. It includes a Streamlit dashboard, review-level sentiment predictions, topic discovery, model evaluation and error analysis, CSV upload/export, and an optional pretrained DistilBERT comparison.

## Run on Windows

From PowerShell in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). To run the focused tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

### Optional DistilBERT

The app's classical NLP workflow runs without downloading pretrained model weights. To enable the optional transformer pages:

```powershell
python -m pip install -r requirements-transformer.txt
```

The first DistilBERT request downloads a pretrained checkpoint from Hugging Face and therefore needs internet access. This model is an optional zero-shot reference, not fine-tuned on your data. If it is unavailable, the TF-IDF and Naive Bayes workflows still work.

## Features

- **Overview:** predicted sentiment, category breakdown, monthly review trends, dominant review themes, and a product-wise buying guide.
- **Review explorer:** explain a new review with confidence and positive/negative phrases, or filter and download customer-friendly batch predictions.
- **Model lab:** compare CountVectorizer + Multinomial Naive Bayes against TF-IDF + Logistic Regression, inspect holdout metrics/confusion matrix/errors, and explore influential TF-IDF terms.
- **Topic discovery:** fit an NMF model over TF-IDF review vectors and inspect topic keywords and counts.
- **Data upload:** accept common review schemas such as `reviewText`, `overall`, `stars`, `sentiment`, `category`, and `date`.
- **Optional transformer:** compare pretrained DistilBERT with the classical models on the same held-out examples.

The buying guide uses simple review-share thresholds: at least 65% positive is **Recommended (Best Buy)**, 45–64.9% is **Average (Mixed Reviews)**, and below 45% is **Avoid (High Complaints)**. These are summaries of model predictions, not guarantees. Batch results show confidence as a percentage and classify surety as High (80%+), Moderate (60–79.9%), or Mixed / Conflicting Review (below 60%).

## Dataset

`data/sample_reviews.csv` contains 60 hand-curated, synthetic demonstration reviews balanced across positive and negative sentiment and three product categories. It is included to make the app runnable offline; it is **not** a real customer dataset, a random sample, or evidence of expected production performance.

For research or a real evaluation, use a dataset with suitable usage rights, such as the [UCSD Amazon Reviews collection](https://cseweb.ucsd.edu/~jmcauley/datasets.html), select and document a subset, and upload it in the sidebar. The app expects one text column (`review_text`, `clean_text`, `reviewText`, `review_body`, `review`, `text`, `content`, or `body`). Labels and metadata are optional:

| Canonical field | Accepted examples | Use |
|---|---|---|
| `review_text` | `clean_text`, `reviewText`, `review_body`, `review`, `text`, `content`, `body` | Required model input |
| `rating` | `overall`, `stars`, `score` | Derive binary labels from 1–2 and 4–5 stars |
| `sentiment` | `label`, `polarity` | Optional positive/negative labels |
| `review_date` | `date`, `timestamp`, `time` | Review trend chart |
| `product_category` | `category`, `product_type` | Category analysis |
| `product_name` | `product`, `item`, `product_id`, `asin` | Review display |

Neutral/three-star rows are retained for analysis but excluded from the binary training task. If an uploaded file does not have enough labeled examples, the application uses the bundled demonstration reviews for model training and labels which data was used.

## Architecture

```text
CSV / new review
  -> column mapping, text normalization, empty-row removal
  -> CountVectorizer + Multinomial Naive Bayes baseline
  -> TF-IDF + Logistic Regression baseline and review prediction
  -> NMF topic discovery + optional pretrained DistilBERT
  -> stratified holdout evaluation, confusion matrix, error inspection
  -> Streamlit dashboard, review explorer, CSV export
```

Negation words (`not`, `no`, `nor`, `never`, `hardly`, `barely`) are retained during stop-word filtering. Stemming/lemmatization is not applied. The model comparison uses the same fixed, stratified 75/25 split (`random_state=42`); the final TF-IDF sentiment model is then refit on all eligible labeled rows for inference.

## Project files

```text
streamlit_app.py              Streamlit entry point and dataset controls
app_pages/                     Overview, review explorer, model lab, methodology
review_intelligence/           Data normalization, models, topics, transformer, cache
data/sample_reviews.csv        Offline demo dataset
tests/                         Focused preprocessing, modeling, topic tests
report.md                      Capstone report
presentation_outline.md        Suggested presentation and demo flow
```

## References

- Course requirements: ETMMTI303 Capstone Project Guidelines, K.R. Mangalam University.
- Public review data reference: [UCSD Amazon Reviews](https://cseweb.ucsd.edu/~jmcauley/datasets.html).
- Optional pretrained checkpoint: [DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).
- Core methods: scikit-learn documentation for [TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting), [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html), [Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression), and [NMF](https://scikit-learn.org/stable/modules/decomposition.html#nmf).

## Limitations

The sample is intentionally small and hand-curated. Model confidence may not be calibrated; sarcasm, mixed opinions, multilingual text, and domain shift can cause errors. NMF keywords are exploratory groupings, not verified root causes. Always validate with a representative held-out dataset and human review before using results for business decisions.
