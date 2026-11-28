"""Entry point for the Product Review Intelligence System."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from review_intelligence.pipeline import validate_training_reviews
from review_intelligence.service import get_demo_reviews, get_uploaded_reviews


st.set_page_config(
    page_title="Review intelligence",
    page_icon=":material/rate_review:",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --slate-page: #F8FAFC;
        --slate-card: #FFFFFF;
        --slate-border: #E2E8F0;
        --slate-text: #0F172A;
        --slate-muted: #64748B;
        --emerald: #10B981;
        --rose: #EF4444;
        --amber: #F59E0B;
        --indigo: #4F46E5;
    }
    [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: var(--slate-page);
    }
    [data-testid="stHeader"] { background: rgba(248, 250, 252, 0.94); }
    [data-testid="stSidebar"] {
        background: var(--slate-card);
        border-right: 1px solid var(--slate-border);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    #MainMenu, footer { visibility: hidden; }
    h1, h2, h3 { color: var(--slate-text); letter-spacing: -0.025em; }
    [data-testid="stMetric"] {
        background: var(--slate-card);
        border: 1px solid var(--slate-border);
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] p { color: var(--slate-muted); font-weight: 600; }
    [data-testid="stMetricValue"] { color: var(--slate-text); font-weight: 750; }
    [data-testid="stBaseButton-primary"] {
        background: var(--indigo);
        border-color: var(--indigo);
        border-radius: 9px;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"], [data-testid="stPlotlyChart"] {
        border-radius: 12px;
    }
    .hero-banner {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 1.35rem 1.6rem;
        margin: 0.25rem 0 1.5rem;
        color: #FFFFFF;
        background: linear-gradient(115deg, #312E81 0%, #4F46E5 60%, #6366F1 100%);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 16px;
        box-shadow: 0 10px 24px rgba(79,70,229,0.16);
    }
    .hero-title { font-size: 1.38rem; font-weight: 750; letter-spacing: -0.025em; }
    .hero-subtitle { margin-top: 0.3rem; color: #E0E7FF; font-size: 0.91rem; }
    .hero-pills { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 0.55rem; }
    .hero-pill {
        padding: 0.48rem 0.75rem;
        color: #FFFFFF;
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 999px;
        font-size: 0.8rem;
        white-space: nowrap;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.36rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .verdict-recommended { color: #047857; background: #D1FAE5; }
    .verdict-average { color: #B45309; background: #FEF3C7; }
    .verdict-avoid { color: #BE123C; background: #FFE4E6; }
    .sentiment-positive { color: #047857; }
    .sentiment-negative { color: #BE123C; }
    .buying-guide-wrap {
        overflow-x: auto;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    table.buying-guide {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.87rem;
    }
    .buying-guide th, .buying-guide td {
        padding: 0.78rem 0.85rem;
        border-bottom: 1px solid #E2E8F0;
        text-align: left;
        vertical-align: top;
    }
    .buying-guide th {
        color: #475569;
        background: #F8FAFC;
        font-size: 0.76rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .buying-guide tr:last-child td { border-bottom: 0; }
    .verdict-card {
        padding: 1.3rem 1.45rem;
        border: 1px solid #E2E8F0;
        border-left: 5px solid var(--indigo);
        border-radius: 12px;
        background: #FFFFFF;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05);
    }
    .verdict-card.positive { border-left-color: var(--emerald); }
    .verdict-card.negative { border-left-color: var(--rose); }
    .verdict-card-label { color: #64748B; font-size: 0.78rem; font-weight: 700; }
    .verdict-card-value { margin-top: 0.3rem; color: #0F172A; font-size: 1.45rem; font-weight: 800; }
    .verdict-card-explanation { margin-top: 0.45rem; color: #475569; }
    .feature-chip {
        display: inline-block;
        margin: 0.18rem 0.25rem 0.18rem 0;
        padding: 0.34rem 0.6rem;
        color: #334155;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 999px;
        font-size: 0.79rem;
    }
    .feature-chip.positive { color: #047857; background: #ECFDF5; border-color: #A7F3D0; }
    .feature-chip.negative { color: #BE123C; background: #FFF1F2; border-color: #FECDD3; }
    @media (max-width: 720px) {
        .hero-banner { align-items: flex-start; flex-direction: column; padding: 1rem; }
        .hero-pills { justify-content: flex-start; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "reviews" not in st.session_state:
    demo_reviews = get_demo_reviews()
    st.session_state["reviews"] = demo_reviews
    st.session_state["training_reviews"] = demo_reviews
    st.session_state["dataset_name"] = "Bundled demo dataset"
    st.session_state["training_source"] = "Bundled demo dataset"

with st.sidebar:
    st.title("Review intelligence")
    st.caption("Product Review Intelligence System")
    data_source = st.segmented_control(
        "Data source",
        options=["Demo data", "Upload CSV"],
        default="Demo data",
        key="data_source",
    )

    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Upload product reviews", type=["csv"])
        if uploaded_file is not None:
            try:
                uploaded_reviews = get_uploaded_reviews(uploaded_file.getvalue())
            except (
                ValueError,
                UnicodeDecodeError,
                OSError,
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
            ) as error:
                st.error(f"Could not read this CSV: {error}")
            else:
                st.session_state["reviews"] = uploaded_reviews
                st.session_state["dataset_name"] = uploaded_file.name
                try:
                    validate_training_reviews(uploaded_reviews)
                except ValueError as training_error:
                    st.session_state["training_reviews"] = get_demo_reviews()
                    st.session_state["training_source"] = (
                        f"Bundled demo dataset (upload not trainable: {training_error})"
                    )
                    st.info(
                        "This CSV does not have enough usable labeled reviews to train both "
                        "sentiment classes. The bundled demo reviews are being used for model "
                        "training; your uploaded reviews are still analyzed."
                    )
                else:
                    st.session_state["training_reviews"] = uploaded_reviews
                    st.session_state["training_source"] = uploaded_file.name
                st.success(f"Loaded {len(uploaded_reviews):,} reviews.")
        elif st.session_state.get("dataset_name") == "Bundled demo dataset":
            st.info("Upload a CSV with a review_text, review, or text column.")
    else:
        demo_reviews = get_demo_reviews()
        st.session_state["reviews"] = demo_reviews
        st.session_state["training_reviews"] = demo_reviews
        st.session_state["dataset_name"] = "Bundled demo dataset"
        st.session_state["training_source"] = "Bundled demo dataset"

    reviews = st.session_state["reviews"]
    st.caption(f"Current data: {st.session_state['dataset_name']} · {len(reviews):,} reviews")
    st.caption(f"Model training data: {st.session_state['training_source']}")

dataset_name = html.escape(str(st.session_state["dataset_name"]))
active_model = "TF-IDF + Logistic Regression"
st.markdown(
    f"""
    <section class="hero-banner">
      <div>
        <div class="hero-title">Product Review Intelligence</div>
        <div class="hero-subtitle">A clear view of what customers love, and what needs attention.</div>
      </div>
      <div class="hero-pills">
        <span class="hero-pill">Dataset · {dataset_name}</span>
        <span class="hero-pill">Reviews · {len(reviews):,}</span>
        <span class="hero-pill">Active model · {active_model}</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

pages = [
    st.Page("app_pages/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("app_pages/review_explorer.py", title="Review explorer", icon=":material/search:"),
    st.Page("app_pages/model_lab.py", title="Model lab", icon=":material/monitoring:"),
    st.Page("app_pages/methodology.py", title="Methodology", icon=":material/menu_book:"),
]
page = st.navigation(pages)
page.run()
