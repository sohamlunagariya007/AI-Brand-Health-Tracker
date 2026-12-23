
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

DATA_FILE = Path(
    "reports/absa/aspect_sentiment_distribution.csv"
)

st.set_page_config(
    page_title="Competitive Brand Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("AI Brand Health Tracker")
st.subheader("Competitive Aspect Intelligence")

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

if not DATA_FILE.exists():
    st.error(f"Data file not found: {DATA_FILE}")
    st.stop()

df = pd.read_csv(DATA_FILE)

required = [
    "brand",
    "aspect",
    "total_mentions",
    "negative_rate",
    "positive_rate",
    "neutral_rate"
]

missing = [col for col in required if col not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

df["brand"] = df["brand"].astype(str)
df["aspect"] = df["aspect"].astype(str)

# -----------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------

st.sidebar.header("Filters")

brands = sorted(df["brand"].unique())

selected_brands = st.sidebar.multiselect(
    "Select Brands",
    brands,
    default=brands
)

aspects = sorted(df["aspect"].unique())

selected_aspects = st.sidebar.multiselect(
    "Select Aspects",
    aspects,
    default=aspects
)

filtered = df[
    df["brand"].isin(selected_brands)
    & df["aspect"].isin(selected_aspects)
].copy()

if filtered.empty:
    st.warning("No data available for these filters.")
    st.stop()

# -----------------------------------------
# OVERALL KPIs
# -----------------------------------------

st.markdown("## Overall Brand Performance")

kpi = (
    filtered.groupby("brand")
    .apply(
        lambda x: pd.Series({
            "total_mentions": x["total_mentions"].sum(),
            "negative_mentions": (
                x["negative_rate"] * x["total_mentions"] / 100
            ).sum(),
            "positive_mentions": (
                x["positive_rate"] * x["total_mentions"] / 100
            ).sum()
        }),
        include_groups=False
    )
    .reset_index()
)

kpi["negative_rate"] = (
    kpi["negative_mentions"] / kpi["total_mentions"] * 100
)

kpi["positive_rate"] = (
    kpi["positive_mentions"] / kpi["total_mentions"] * 100
)

cols = st.columns(len(kpi))

for i, row in kpi.iterrows():
    cols[i].metric(
        f"{row['brand']} Negative Rate",
        f"{row['negative_rate']:.1f}%"
    )

# -----------------------------------------
# CHART 1: NEGATIVE SENTIMENT COMPARISON
# -----------------------------------------

st.markdown("## 1. Negative Sentiment by Aspect")

fig1 = px.bar(
    filtered,
    x="aspect",
    y="negative_rate",
    color="brand",
    barmode="group",
    title="Negative Sentiment Rate Across Brands",
    labels={
        "negative_rate": "Negative Sentiment (%)",
        "aspect": "Customer Aspect"
    },
    hover_data=["total_mentions"]
)

st.plotly_chart(fig1, use_container_width=True)

# -----------------------------------------
# CHART 2: SENTIMENT DISTRIBUTION
# -----------------------------------------

st.markdown("## 2. Sentiment Distribution")

sentiment_long = filtered.melt(
    id_vars=["brand", "aspect"],
    value_vars=[
        "positive_rate",
        "neutral_rate",
        "negative_rate"
    ],
    var_name="sentiment",
    value_name="percentage"
)

sentiment_long["sentiment"] = (
    sentiment_long["sentiment"]
    .str.replace("_rate", "", regex=False)
    .str.title()
)

fig2 = px.bar(
    sentiment_long,
    x="aspect",
    y="percentage",
    color="sentiment",
    facet_col="brand",
    barmode="group",
    title="Sentiment Distribution by Brand and Aspect"
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------
# CHART 3: BRAND PAIN POINTS
# -----------------------------------------

st.markdown("## 3. Brand Pain Points")

fig3 = px.bar(
    filtered.sort_values("negative_rate", ascending=False),
    x="negative_rate",
    y="aspect",
    color="brand",
    orientation="h",
    title="Highest Negative Sentiment Aspects",
    labels={
        "negative_rate": "Negative Sentiment (%)",
        "aspect": "Aspect"
    }
)

st.plotly_chart(fig3, use_container_width=True)

# -----------------------------------------
# CHART 4: POSITIVE VS NEGATIVE
# -----------------------------------------

st.markdown("## 4. Positive vs Negative Sentiment")

fig4 = px.scatter(
    filtered,
    x="positive_rate",
    y="negative_rate",
    color="brand",
    size="total_mentions",
    hover_name="aspect",
    title="Positive vs Negative Aspect Sentiment",
    labels={
        "positive_rate": "Positive Sentiment (%)",
        "negative_rate": "Negative Sentiment (%)"
    }
)

st.plotly_chart(fig4, use_container_width=True)

# -----------------------------------------
# DATA TABLE
# -----------------------------------------

st.markdown("## 5. Detailed Competitive Data")

st.dataframe(
    filtered.sort_values(
        ["aspect", "negative_rate"],
        ascending=[True, False]
    ),
    use_container_width=True,
    hide_index=True
)

# -----------------------------------------
# DOWNLOAD REPORT
# -----------------------------------------

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Competitive Analysis CSV",
    data=csv,
    file_name="competitive_brand_analysis.csv",
    mime="text/csv"
)

st.success("Competitive Intelligence Dashboard Loaded!")
