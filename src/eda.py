
import pandas as pd
import plotly.express as px
from pathlib import Path
from collections import Counter
import re

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = Path("data/processed/combined_reviews.csv")

OUTPUT_DIR = Path("reports/eda")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOCAL_BRAND = "Blinkit"

# Basic English stopwords
STOPWORDS = {
    "the", "is", "was", "are", "were", "a", "an",
    "and", "or", "but", "to", "of", "in", "on",
    "for", "with", "it", "this", "that", "my",
    "i", "me", "we", "you", "they", "he", "she",
    "have", "has", "had", "be", "been", "being",
    "very", "so", "too", "as", "at", "by", "from",
    "not", "no", "do", "did", "does", "will",
    "just", "app", "one", "all", "its", "their"
}


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run data_cleaning.py first."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "brand",
        "review_text",
        "cleaned_text",
        "rating",
        "is_usable",
        "review_length"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df["is_usable"] = (
        df["is_usable"].astype(str).str.lower()
        .eq("true")
    )

    return df


# ==========================================
# 3. BRAND-LEVEL STATISTICS
# ==========================================

def brand_statistics(df):

    rating_df = df[df["is_usable"]].copy()

    summary = (
        rating_df.groupby("brand")
        .agg(
            total_valid_reviews=("rating", "count"),
            average_rating=("rating", "mean"),
            median_rating=("rating", "median"),
            rating_std=("rating", "std")
        )
        .reset_index()
    )

    summary["positive_rating_pct"] = (
        rating_df.assign(
            positive=rating_df["rating"] >= 4
        )
        .groupby("brand")["positive"]
        .mean()
        .values * 100
    )

    summary["negative_rating_pct"] = (
        rating_df.assign(
            negative=rating_df["rating"] <= 2
        )
        .groupby("brand")["negative"]
        .mean()
        .values * 100
    )

    summary.to_csv(
        OUTPUT_DIR / "brand_statistics.csv",
        index=False
    )

    print("\nBRAND STATISTICS")
    print(summary.round(2).to_string(index=False))

    return summary


# ==========================================
# 4. RATING DISTRIBUTION
# ==========================================

def rating_analysis(df):

    valid_df = df[df["is_usable"]].copy()

    distribution = (
        valid_df.groupby(["brand", "rating"])
        .size()
        .reset_index(name="review_count")
    )

    distribution.to_csv(
        OUTPUT_DIR / "rating_distribution.csv",
        index=False
    )

    # Interactive rating chart
    fig = px.bar(
        distribution,
        x="rating",
        y="review_count",
        color="brand",
        barmode="group",
        title="Customer Rating Distribution",
        labels={
            "rating": "Star Rating",
            "review_count": "Number of Reviews"
        }
    )

    fig.write_html(
        OUTPUT_DIR / "rating_distribution.html"
    )

    # Percentage-based distribution
    percentage = distribution.copy()

    percentage["percentage"] = (
        percentage["review_count"]
        / percentage.groupby("brand")[
            "review_count"
        ].transform("sum") * 100
    )

    percentage.to_csv(
        OUTPUT_DIR / "rating_percentages.csv",
        index=False
    )

    fig2 = px.bar(
        percentage,
        x="rating",
        y="percentage",
        color="brand",
        barmode="group",
        title="Rating Distribution by Percentage",
        labels={
            "rating": "Star Rating",
            "percentage": "Percentage of Reviews"
        }
    )

    fig2.write_html(
        OUTPUT_DIR / "rating_percentages.html"
    )


# ==========================================
# 5. REVIEW VOLUME ANALYSIS
# ==========================================

def review_volume_analysis(df):

    volume = (
        df.groupby("brand")
        .size()
        .reset_index(name="review_count")
    )

    volume.to_csv(
        OUTPUT_DIR / "review_volume.csv",
        index=False
    )

    fig = px.bar(
        volume,
        x="brand",
        y="review_count",
        color="brand",
        title="Total Reviews by Brand"
    )

    fig.write_html(
        OUTPUT_DIR / "review_volume.html"
    )


# ==========================================
# 6. TEXT ANALYSIS
# ==========================================

def get_top_words(texts, top_n=20):

    words = []

    for text in texts.dropna():

        tokens = re.findall(
            r"\b[a-zA-Z]{2,}\b",
            str(text).lower()
        )

        for word in tokens:

            if word not in STOPWORDS:
                words.append(word)

    return Counter(words).most_common(top_n)


def text_analysis(df):

    all_results = []

    for brand in df["brand"].unique():

        brand_df = df[
            df["brand"] == brand
        ]

        top_words = get_top_words(
            brand_df["cleaned_text"]
        )

        for word, count in top_words:

            all_results.append({
                "brand": brand,
                "word": word,
                "frequency": count
            })

        print(f"\nTOP WORDS: {brand}")
        print(top_words)

    word_df = pd.DataFrame(all_results)

    word_df.to_csv(
        OUTPUT_DIR / "top_words.csv",
        index=False
    )

    # Blinkit-specific keyword chart
    blinkit_words = word_df[
        word_df["brand"] == FOCAL_BRAND
    ]

    if not blinkit_words.empty:

        fig = px.bar(
            blinkit_words,
            x="frequency",
            y="word",
            orientation="h",
            title="Most Frequent Words in Blinkit Reviews"
        )

        fig.write_html(
            OUTPUT_DIR / "blinkit_top_words.html"
        )


# ==========================================
# 7. REVIEW QUALITY ANALYSIS
# ==========================================

def review_quality_analysis(df):

    quality = (
        df.groupby("brand")
        .agg(
            total_reviews=("review_id", "count"),
            repeated_texts=("repeated_text", "sum"),
            duplicate_ids=("duplicate_id", "sum"),
            short_reviews=("short_review", "sum"),
            average_text_length=("review_length", "mean")
        )
        .reset_index()
    )

    quality.to_csv(
        OUTPUT_DIR / "review_quality.csv",
        index=False
    )

    print("\nREVIEW QUALITY")
    print(quality.round(2).to_string(index=False))


# ==========================================
# 8. MAIN FUNCTION
# ==========================================

def main():

    print("Starting Exploratory Data Analysis...")

    df = load_data()

    print("\nDataset Shape:", df.shape)

    print("\nBrand Counts:")
    print(df["brand"].value_counts())

    brand_statistics(df)

    rating_analysis(df)

    review_volume_analysis(df)

    text_analysis(df)

    review_quality_analysis(df)

    print("\nEDA COMPLETED SUCCESSFULLY!")

    print("Reports saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
