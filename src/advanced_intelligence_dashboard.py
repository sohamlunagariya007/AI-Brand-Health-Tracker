
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="AI Brand Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("AI Brand Health Intelligence Dashboard")
st.caption(
    "Advanced NLP | Customer Experience | Competitive Intelligence"
)

# -----------------------------
# FILE PATHS
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports" / "advanced_nlp"

ABSA_FILE = REPORT_DIR / "multilingual_absa_results.csv"
PAIN_FILE = REPORT_DIR / "customer_pain_points_detailed.csv"
STRATEGY_FILE = REPORT_DIR / "strategic_recommendations.csv"


# -----------------------------
# LOAD DATA
# -----------------------------

@st.cache_data
def load_data():

    absa = pd.read_csv(ABSA_FILE)
    pain = pd.read_csv(PAIN_FILE)
    strategy = pd.read_csv(STRATEGY_FILE)

    return absa, pain, strategy


try:
    absa, pain, strategy = load_data()

except FileNotFoundError as e:
    st.error(f"Required report file not found: {e}")
    st.info(
        "Run the previous Phase 5 scripts before launching "
        "this dashboard."
    )
    st.stop()


# -----------------------------
# VALIDATE COLUMNS
# -----------------------------

required_absa = [
    "brand",
    "review_id",
    "aspect",
    "aspect_sentiment"
]

required_pain = [
    "brand",
    "review_id",
    "pain_point",
    "aspect_sentiment"
]

for column in required_absa:
    if column not in absa.columns:
        st.error(f"Missing column in ABSA data: {column}")
        st.stop()

for column in required_pain:
    if column not in pain.columns:
        st.error(f"Missing column in pain-point data: {column}")
        st.stop()

if "recommended_action" not in strategy.columns:
    st.error("Missing recommended_action in strategic recommendations.")
    st.stop()


# -----------------------------
# CLEAN DATA
# -----------------------------

absa["aspect_sentiment"] = (
    absa["aspect_sentiment"].astype(str).str.lower().str.strip()
)

pain["aspect_sentiment"] = (
    pain["aspect_sentiment"].astype(str).str.lower().str.strip()
)

brands = sorted(absa["brand"].dropna().unique().tolist())

if not brands:
    st.error("No brand data found.")
    st.stop()


# -----------------------------
# SIDEBAR FILTERS
# -----------------------------

st.sidebar.header("Dashboard Filters")

selected_brands = st.sidebar.multiselect(
    "Select brands",
    options=brands,
    default=brands
)

if not selected_brands:
    st.warning("Please select at least one brand.")
    st.stop()

filtered_absa = absa[
    absa["brand"].isin(selected_brands)
].copy()

filtered_pain = pain[
    (pain["brand"].isin(selected_brands))
    & (pain["aspect_sentiment"] == "negative")
].copy()

filtered_strategy = strategy[
    strategy["brand"].isin(selected_brands)
].copy()


# -----------------------------
# KPI SECTION
# -----------------------------

total_reviews = filtered_absa["review_id"].nunique()

negative_reviews = filtered_absa[
    filtered_absa["aspect_sentiment"] == "negative"
]["review_id"].nunique()

negative_percentage = (
    negative_reviews / total_reviews * 100
    if total_reviews else 0
)

unique_aspects = filtered_absa["aspect"].nunique()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Reviews Analysed", f"{total_reviews:,}")
c2.metric("Negative Reviews", f"{negative_reviews:,}")
c3.metric("Negative Review Share", f"{negative_percentage:.1f}%")
c4.metric("Aspects Detected", unique_aspects)


# -----------------------------
# SENTIMENT ANALYSIS
# -----------------------------

st.header("1. Multilingual Aspect-Level Sentiment")

sentiment_summary = (
    filtered_absa.groupby(
        ["brand", "aspect_sentiment"]
    )["review_id"]
    .nunique()
    .reset_index(name="reviews")
)

fig_sentiment = px.bar(
    sentiment_summary,
    x="brand",
    y="reviews",
    color="aspect_sentiment",
    barmode="group",
    title="Sentiment Distribution by Brand",
    labels={
        "brand": "Brand",
        "reviews": "Unique Reviews",
        "aspect_sentiment": "Sentiment"
    }
)

st.plotly_chart(fig_sentiment, use_container_width=True)


# -----------------------------
# ASPECT PERFORMANCE
# -----------------------------

st.header("2. Brand Performance by Aspect")

aspect_summary = (
    filtered_absa.groupby(
        ["brand", "aspect", "aspect_sentiment"]
    )["review_id"]
    .nunique()
    .reset_index(name="reviews")
)

aspect_summary["total_reviews"] = (
    aspect_summary.groupby(["brand", "aspect"])["reviews"]
    .transform("sum")
)

aspect_summary["share_percent"] = (
    aspect_summary["reviews"]
    / aspect_summary["total_reviews"]
    * 100
)

negative_aspects = aspect_summary[
    aspect_summary["aspect_sentiment"] == "negative"
]

if not negative_aspects.empty:

    fig_aspect = px.bar(
        negative_aspects,
        x="aspect",
        y="share_percent",
        color="brand",
        barmode="group",
        title="Negative Sentiment Share by Aspect",
        labels={
            "aspect": "Customer Experience Aspect",
            "share_percent": "Negative Share (%)"
        }
    )

    st.plotly_chart(fig_aspect, use_container_width=True)

else:
    st.info("No negative aspect records available.")


# -----------------------------
# CUSTOMER PAIN POINTS
# -----------------------------

st.header("3. Customer Pain Point Analysis")

if not filtered_pain.empty:

    pain_summary = (
        filtered_pain.groupby(["brand", "pain_point"])
        ["review_id"]
        .nunique()
        .reset_index(name="negative_reviews")
    )

    fig_pain = px.bar(
        pain_summary,
        x="pain_point",
        y="negative_reviews",
        color="brand",
        barmode="group",
        title="Most Reported Negative Customer Experiences"
    )

    st.plotly_chart(fig_pain, use_container_width=True)

    st.subheader("Pain Point Data")
    st.dataframe(
        pain_summary.sort_values(
            "negative_reviews",
            ascending=False
        ),
        use_container_width=True
    )

else:
    st.info("No negative pain-point records found.")


# -----------------------------
# STRATEGIC RECOMMENDATIONS
# -----------------------------

st.header("4. AI-Driven Strategic Recommendations")

display_columns = [
    col for col in [
        "brand",
        "pain_point",
        "negative_reviews",
        "review_share_percent",
        "recommended_action"
    ]
    if col in filtered_strategy.columns
]

st.dataframe(
    filtered_strategy[display_columns].sort_values(
        "negative_reviews",
        ascending=False
    ),
    use_container_width=True
)


# -----------------------------
# DOWNLOAD REPORTS
# -----------------------------

st.header("5. Download Reports")

csv_data = filtered_strategy.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Strategic Recommendations",
    data=csv_data,
    file_name="brand_strategic_recommendations.csv",
    mime="text/csv"
)

st.success("Advanced Brand Intelligence Dashboard loaded successfully.")

st.caption(
    "Note: Sentiment and pain-point outputs are model-generated "
    "estimates and should be validated before business decisions."
)
