"""Reusable Streamlit presentation helpers for customer-facing insights."""

from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from review_intelligence.insights import (
    VERDICT_AVERAGE,
    VERDICT_AVOID,
    VERDICT_RECOMMENDED,
    add_customer_labels,
)


_VERDICT_CLASSES = {
    VERDICT_RECOMMENDED: "verdict-recommended",
    VERDICT_AVERAGE: "verdict-average",
    VERDICT_AVOID: "verdict-avoid",
}

_VERDICT_COLORS = {
    VERDICT_RECOMMENDED: "#10B981",
    VERDICT_AVERAGE: "#F59E0B",
    VERDICT_AVOID: "#EF4444",
}


def render_buying_guide(guide: pd.DataFrame, *, chart_key: str) -> None:
    """Render a readable product verdict table and ranked horizontal chart."""
    if guide.empty:
        st.info("There are no reviews to summarize yet.")
        return

    st.caption(
        "Verdicts use model-predicted sentiment. Treat them as a quick review summary, "
        "not a guarantee about product quality."
    )
    columns = [
        "Product",
        "Category",
        "Total Reviews",
        "Positive %",
        "Negative %",
        "Top Praised Features",
        "Top Complaints",
        "Customer Verdict",
    ]
    header = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body_rows: list[str] = []
    for row in guide[columns].itertuples(index=False, name=None):
        cells: list[str] = []
        for column, value in zip(columns, row):
            if column == "Customer Verdict":
                badge_class = _VERDICT_CLASSES.get(str(value), "")
                content = (
                    f'<span class="verdict-badge {badge_class}">'
                    f"{html.escape(str(value))}</span>"
                )
            elif column in {"Positive %", "Negative %"}:
                content = f"{float(value):.1f}%"
            else:
                content = html.escape(str(value))
            cells.append(f"<td>{content}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    st.markdown(
        '<div class="buying-guide-wrap"><table class="buying-guide">'
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
        "</table></div>",
        unsafe_allow_html=True,
    )

    chart = guide.sort_values("Positive %", ascending=True).copy()
    chart["Product and category"] = chart.apply(
        lambda row: f"{row['Product']} · {row['Category']}", axis=1
    )
    chart["Verdict color"] = chart["Customer Verdict"].map(_VERDICT_COLORS)
    figure = px.bar(
        chart,
        x="Positive %",
        y="Product and category",
        color="Verdict color",
        color_discrete_map={color: color for color in _VERDICT_COLORS.values()},
        custom_data=["Total Reviews", "Negative %", "Customer Verdict"],
        labels={"Positive %": "Positive reviews", "Product and category": ""},
        orientation="h",
    )
    figure.update_traces(
        marker_line_width=0,
        hovertemplate=(
            "<b>%{y}</b><br>Positive: %{x:.1f}%<br>Reviews: %{customdata[0]}"
            "<br>Negative: %{customdata[1]:.1f}%<br>%{customdata[2]}<extra></extra>"
        ),
        texttemplate="%{x:.0f}%",
        textposition="outside",
        cliponaxis=False,
    )
    figure.update_layout(
        height=max(300, 58 * len(chart)),
        showlegend=False,
        margin={"l": 8, "r": 54, "t": 12, "b": 12},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#334155"},
        xaxis={"range": [0, 112], "ticksuffix": "%", "gridcolor": "#E2E8F0"},
        yaxis={"gridcolor": "#FFFFFF"},
    )
    st.plotly_chart(figure, width="stretch", key=chart_key)


def customer_batch_table(predictions: pd.DataFrame, guide: pd.DataFrame) -> pd.DataFrame:
    """Return user-safe batch rows with percent confidence and product verdict."""
    labeled = add_customer_labels(predictions, guide)
    display = pd.DataFrame(
        {
            "Product": labeled["product_name"].astype(str),
            "Category": labeled["product_category"].astype(str),
            "Review": labeled["review_text"].astype(str),
            "Predicted sentiment": labeled["predicted_sentiment"].astype(str),
            "Model surety": labeled["Confidence"],
            "Surety level": labeled["Surety Level"],
            "Customer verdict": labeled["Customer Verdict"],
        }
    )
    return display


def render_customer_batch_table(predictions: pd.DataFrame, guide: pd.DataFrame) -> None:
    """Render confidence summaries, filters, and a clean customer CSV download."""
    table = customer_batch_table(predictions, guide)
    if table.empty:
        st.info("There are no reviews to show.")
        return

    confidences = pd.to_numeric(predictions["confidence"], errors="coerce")
    positive_share = float(predictions["predicted_sentiment"].eq("positive").mean() * 100)
    negative_share = float(predictions["predicted_sentiment"].eq("negative").mean() * 100)
    average_surety = float(confidences.mean() * 100) if confidences.notna().any() else 0.0
    with st.container(horizontal=True):
        st.metric("Total reviews", f"{len(predictions):,}", border=True)
        st.metric("Positive share", f"{positive_share:.1f}%", border=True)
        st.metric("Negative share", f"{negative_share:.1f}%", border=True)
        st.metric("Average model surety", f"{average_surety:.1f}%", border=True)

    st.caption(
        "Reviews under 60% surety contain unclear or conflicting model signals and may include "
        "both praise and complaints. Surety is a model score, not a guarantee."
    )

    categories = sorted(table["Category"].dropna().unique().tolist())
    products = sorted(table["Product"].dropna().unique().tolist())
    sentiments = sorted(table["Predicted sentiment"].dropna().unique().tolist())
    verdict_surety_values = sorted(
        set(table["Customer verdict"].dropna())
        | set(table["Surety level"].dropna())
    )
    filter_columns = st.columns(5)
    selected_categories = filter_columns[0].multiselect(
        "Category", categories, default=categories, key="batch_category_filter"
    )
    selected_products = filter_columns[1].multiselect(
        "Product", products, default=products, key="batch_product_filter"
    )
    selected_sentiments = filter_columns[2].multiselect(
        "Predicted sentiment", sentiments, default=sentiments, key="batch_sentiment_filter"
    )
    selected_verdicts = filter_columns[3].multiselect(
        "Verdict / surety",
        verdict_surety_values,
        default=verdict_surety_values,
        key="batch_verdict_filter",
    )
    keyword = filter_columns[4].text_input(
        "Search reviews", placeholder="Type a keyword", key="batch_keyword_filter"
    )

    mask = (
        table["Category"].isin(selected_categories)
        & table["Product"].isin(selected_products)
        & table["Predicted sentiment"].isin(selected_sentiments)
        & (
            table["Customer verdict"].isin(selected_verdicts)
            | table["Surety level"].isin(selected_verdicts)
        )
    )
    if keyword.strip():
        query = keyword.strip().casefold()
        searchable = (
            table["Review"].str.casefold()
            + " "
            + table["Product"].str.casefold()
            + " "
            + table["Category"].str.casefold()
        )
        mask &= searchable.str.contains(query, regex=False, na=False)

    filtered = table.loc[mask].reset_index(drop=True)
    st.caption(f"Showing {len(filtered):,} of {len(table):,} reviews.")
    st.dataframe(filtered, hide_index=True)
    st.download_button(
        "Download filtered customer report",
        data=filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="customer_review_summary.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_customer_report",
    )
