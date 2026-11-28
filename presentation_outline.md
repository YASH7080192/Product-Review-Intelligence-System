# Presentation outline: Product Review Intelligence System

## Slide 1 — Title and team

- Product Review Intelligence System
- ETMMTI303 — Language Technologies and Text Intelligence
- Team members, guide, and semester

## Slide 2 — Problem and users

- E-commerce teams receive more review text than they can manually inspect.
- Target users: product managers and customer-experience analysts.
- Goal: summarize sentiment and recurring review concerns while keeping individual examples inspectable.

## Slide 3 — Data and scope

- Show the CSV schema and the bundled 60-row offline demonstration dataset.
- Clearly state that bundled examples are hand-curated and do not represent real customer data.
- For empirical claims, upload a licensed public review dataset and report its source, size, labels, and class distribution.

## Slide 4 — End-to-end architecture

```text
CSV / review text -> preprocessing -> BoW / TF-IDF -> NB / Logistic Regression
                                      -> NMF topics -> optional DistilBERT
                  -> holdout evaluation -> dashboard and CSV export
```

## Slide 5 — Preprocessing and text representations

- Normalize markup, URLs, case, punctuation, and whitespace.
- Retain negation terms; exclude 3-star reviews from binary supervised training.
- Compare bag-of-words counts and TF-IDF weighted unigrams/bigrams.

## Slide 6 — Models and topic discovery

- Baseline: CountVectorizer + Multinomial Naive Bayes.
- Classical classifier: TF-IDF + Logistic Regression.
- Topic modeling: TF-IDF + NMF with readable keyword summaries.
- Optional pretrained DistilBERT is a domain-mismatched reference, not a fine-tuned result.

## Slide 7 — Evaluation and error analysis

- Demonstrate the stratified 75/25 holdout, fixed random seed, accuracy, macro F1, per-class report, and confusion matrix.
- Populate final reported numbers from Model lab using the selected real/public dataset.
- Open misclassified reviews and explain ambiguity, mixed sentiment, sarcasm, or coverage gaps.

## Slide 8 — Live demo

1. Open Overview and point out sentiment, product categories, topics, and review trends.
2. Upload a CSV with a `reviewText` and `overall` column.
3. Analyze one new review and inspect confidence.
4. Open Model lab and explain baseline comparison and errors.
5. Download batch predictions.

## Slide 9 — Limitations and next steps

- Small or imbalanced data, domain shift, mixed sentiment, sarcasm, calibration, privacy, and dataset licensing.
- Validate on more products and an unseen test set; consider domain adaptation only when data and compute are available.
- Use topics for triage, not as verified root causes.

## Slide 10 — Questions

- Summarize the user value and show where to run the project from README.
