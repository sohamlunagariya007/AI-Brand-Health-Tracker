
import pandas as pd
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/processed/combined_reviews.csv")
OUTPUT_DIR = Path("reports/sentiment")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "brand",
    "review_text",
    "rating",
    "is_usable"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df["is_usable"] = (
    df["is_usable"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

df["review_text"] = df["review_text"].fillna("").astype(str)

# --------------------------------------------------
# 3. INITIALIZE VADER
# --------------------------------------------------

analyzer = SentimentIntensityAnalyzer()

# --------------------------------------------------
# 4. SENTIMENT CLASSIFICATION
# --------------------------------------------------

def analyze_sentiment(text):

    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return pd.Series({
        "positive_score": scores["pos"],
        "negative_score": scores["neg"],
        "neutral_score": scores["neu"],
        "compound_score": compound,
        "sentiment": sentiment
    })


# --------------------------------------------------
# 5. APPLY SENTIMENT ANALYSIS
# --------------------------------------------------

usable_mask = df["is_usable"].fillna(False)

sentiment_results = df.loc[
    usable_mask, "review_text"
].apply(analyze_sentiment)

df["positive_score"] = None
df["negative_score"] = None
df["neutral_score"] = None
df["compound_score"] = None
df["sentiment"] = "Excluded"

df.loc[
    usable_mask, sentiment_results.columns
] = sentiment_results

print("\nSENTIMENT ANALYSIS COMPLETED")

# --------------------------------------------------
# 6. SAVE REVIEW-LEVEL RESULTS
# --------------------------------------------------

df.to_csv(
    OUTPUT_DIR / "sentiment_results.csv",
    index=False
)

# --------------------------------------------------
# 7. BRAND-WISE SENTIMENT SUMMARY
# --------------------------------------------------

valid_df = df[usable_mask].copy()

sentiment_summary = (
    valid_df.groupby(["brand", "sentiment"])
    .size()
    .unstack(fill_value=0)
)

for sentiment in ["Positive", "Neutral", "Negative"]:
    if sentiment not in sentiment_summary.columns:
        sentiment_summary[sentiment] = 0

sentiment_summary = sentiment_summary[
    ["Positive", "Neutral", "Negative"]
]

sentiment_summary["Total"] = sentiment_summary.sum(axis=1)

sentiment_summary["Positive_pct"] = (
    sentiment_summary["Positive"]
    / sentiment_summary["Total"] * 100
).round(2)

sentiment_summary["Neutral_pct"] = (
    sentiment_summary["Neutral"]
    / sentiment_summary["Total"] * 100
).round(2)

sentiment_summary["Negative_pct"] = (
    sentiment_summary["Negative"]
    / sentiment_summary["Total"] * 100
).round(2)

sentiment_summary.to_csv(
    OUTPUT_DIR / "brand_sentiment_summary.csv"
)

# --------------------------------------------------
# 8. COMPARE SENTIMENT WITH CUSTOMER RATINGS
# --------------------------------------------------

def rating_category(rating):
    if rating >= 4:
        return "Positive Rating"
    elif rating <= 2:
        return "Negative Rating"
    else:
        return "Neutral Rating"


valid_df["rating_category"] = (
    valid_df["rating"].apply(rating_category)
)

comparison = pd.crosstab(
    valid_df["rating_category"],
    valid_df["sentiment"],
    normalize="index"
) * 100

comparison = comparison.round(2)

comparison.to_csv(
    OUTPUT_DIR / "rating_vs_sentiment.csv"
)

# --------------------------------------------------
# 9. PRINT RESULTS
# --------------------------------------------------

print("\nBRAND-WISE SENTIMENT SUMMARY")
print(sentiment_summary.round(2))

print("\nRATING VS SENTIMENT COMPARISON (%)")
print(comparison)

print("\nSAMPLE SENTIMENT PREDICTIONS")
print(
    valid_df[
        ["brand", "review_text", "rating", "compound_score", "sentiment"]
    ].head(10).to_string(index=False)
)

print("\nSENTIMENT ANALYSIS COMPLETED SUCCESSFULLY!")
print(f"Reports saved inside: {OUTPUT_DIR}")
