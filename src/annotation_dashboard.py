
import streamlit as st
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

FILE = Path("reports/evaluation/annotation_worklist.csv")

st.set_page_config(
    page_title="Sentiment Verification",
    page_icon="🔍",
    layout="wide"
)

st.title("AI Brand Health Tracker")
st.subheader("Human Sentiment Verification Dashboard")

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

if not FILE.exists():
    st.error("Annotation worklist not found!")
    st.info(f"Expected file: {FILE}")
    st.stop()

df = pd.read_csv(FILE)

required_columns = [
    "brand",
    "review_id",
    "review_text",
    "vader_sentiment",
    "transformer_sentiment",
    "transformer_confidence",
    "human_sentiment",
    "verified"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# --------------------------------------------------
# 3. FIX DATA TYPES
# --------------------------------------------------

# Explicitly use object dtype for text columns.
# This prevents float64 assignment errors.

text_columns = [
    "human_sentiment",
    "annotator_notes",
    "annotation_status"
]

for col in text_columns:
    if col not in df.columns:
        df[col] = ""
    else:
        df[col] = df[col].fillna("").astype(object)

# Normalize verification status
df["verified"] = (
    df["verified"]
    .fillna(False)
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

# --------------------------------------------------
# 4. DASHBOARD METRICS
# --------------------------------------------------

total_reviews = len(df)
verified_reviews = int(df["verified"].sum())
pending_reviews = total_reviews - verified_reviews

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", total_reviews)
col2.metric("Verified Reviews", verified_reviews)
col3.metric("Pending Reviews", pending_reviews)

if total_reviews > 0:
    progress = verified_reviews / total_reviews
    st.progress(progress)
    st.caption(f"Verification progress: {progress:.1%}")

# --------------------------------------------------
# 5. FILTERS
# --------------------------------------------------

st.sidebar.header("Review Filters")

brands = ["All"] + sorted(
    df["brand"].dropna().astype(str).unique().tolist()
)

selected_brand = st.sidebar.selectbox(
    "Select Brand",
    brands
)

statuses = ["All"] + sorted(
    df["annotation_status"]
    .replace("", "UNASSIGNED")
    .unique()
    .tolist()
)

selected_status = st.sidebar.selectbox(
    "Annotation Status",
    statuses
)

unverified_only = st.sidebar.checkbox(
    "Show unverified reviews only",
    value=True
)

filtered = df.copy()

if selected_brand != "All":
    filtered = filtered[
        filtered["brand"].astype(str) == selected_brand
    ]

if selected_status != "All":
    if selected_status == "UNASSIGNED":
        filtered = filtered[
            filtered["annotation_status"] == ""
        ]
    else:
        filtered = filtered[
            filtered["annotation_status"] == selected_status
        ]

if unverified_only:
    filtered = filtered[~filtered["verified"]]

# --------------------------------------------------
# 6. REVIEW SELECTION
# --------------------------------------------------

st.divider()
st.header("Review Verification")

if filtered.empty:
    st.success("No reviews available for the selected filters.")
    st.stop()

review_indices = filtered.index.tolist()

selected_index = st.selectbox(
    "Choose a review",
    review_indices,
    format_func=lambda i: (
        f"{df.at[i, 'brand']} | "
        f"Review ID: {df.at[i, 'review_id']}"
    )
)

review = df.loc[selected_index]

# --------------------------------------------------
# 7. DISPLAY REVIEW
# --------------------------------------------------

st.markdown("### Customer Review")

st.info(str(review["review_text"]))

st.markdown("### AI Model Predictions")

col1, col2, col3 = st.columns(3)

col1.metric(
    "VADER Prediction",
    str(review["vader_sentiment"])
)

col2.metric(
    "Transformer Prediction",
    str(review["transformer_sentiment"])
)

confidence = pd.to_numeric(
    pd.Series([review["transformer_confidence"]]),
    errors="coerce"
).iloc[0]

col3.metric(
    "Transformer Confidence",
    f"{confidence:.2%}"
    if pd.notna(confidence)
    else "Unavailable"
)

# --------------------------------------------------
# 8. HUMAN VERIFICATION
# --------------------------------------------------

st.divider()
st.markdown("### Human Verification")

sentiment_options = [
    "positive",
    "neutral",
    "negative"
]

existing_label = str(
    review["human_sentiment"]
).strip().lower()

ai_suggestion = str(
    review["transformer_sentiment"]
).strip().lower()

if existing_label in sentiment_options:
    default_index = sentiment_options.index(existing_label)
elif ai_suggestion in sentiment_options:
    default_index = sentiment_options.index(ai_suggestion)
else:
    default_index = 1

human_label = st.radio(
    "Select the correct sentiment:",
    sentiment_options,
    index=default_index,
    horizontal=True
)

existing_notes = str(review["annotator_notes"])

notes = st.text_area(
    "Verification notes",
    value=existing_notes,
    placeholder="Explain why this sentiment was selected..."
)

# --------------------------------------------------
# 9. SAVE VERIFICATION
# --------------------------------------------------

if st.button(
    "Save Human Verification",
    type="primary",
    use_container_width=True
):

    # Save the selected human label
    df.at[selected_index, "human_sentiment"] = str(
        human_label
    )

    df.at[selected_index, "verified"] = True

    df.at[selected_index, "annotator_notes"] = str(
        notes
    )

    df.at[selected_index, "annotation_status"] = (
        "HUMAN_VERIFIED"
    )

    # Save updated CSV
    df.to_csv(FILE, index=False)

    st.success("Human verification saved successfully!")

    st.rerun()

# --------------------------------------------------
# 10. DATA SUMMARY
# --------------------------------------------------

st.divider()

st.markdown("### Verification Summary")

summary = (
    df.groupby(
        ["brand", "annotation_status"],
        dropna=False
    )
    .size()
    .reset_index(name="review_count")
)

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True
)
