
import pandas as pd
import re
import unicodedata
from pathlib import Path

# ----------------------------------
# 1. PROJECT CONFIGURATION
# ----------------------------------

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

BRAND_FILES = {
    "Blinkit": "Blinkit.csv",
    "Instamart": "Instamart.csv",
    "Zepto": "Zepto.csv"
}

REQUIRED_COLUMNS = ["reviewId", "content", "score"]


# ----------------------------------
# 2. TEXT NORMALIZATION
# ----------------------------------

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = unicodedata.normalize("NFKC", str(text))

    # Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_text(text):

    # Preserve original review separately
    text = normalize_text(text)

    # Standardize case for NLP
    text = text.lower()

    return text


# ----------------------------------
# 3. LOAD AND STANDARDIZE DATA
# ----------------------------------

def load_datasets():

    all_datasets = []

    for brand, filename in BRAND_FILES.items():

        file_path = RAW_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        # Check required columns
        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{brand}: Missing columns {missing_columns}"
            )

        # Keep only required source columns
        df = df[REQUIRED_COLUMNS].copy()

        # Add focal/competitor identity
        df["brand"] = brand

        all_datasets.append(df)

    combined_df = pd.concat(
        all_datasets,
        ignore_index=True
    )

    return combined_df


# ----------------------------------
# 4. DATA CLEANING
# ----------------------------------

def clean_dataset(df):

    df = df.copy()

    initial_count = len(df)

    # Standardize column names
    df = df.rename(columns={
        "reviewId": "review_id",
        "content": "review_text",
        "score": "rating"
    })

    # Preserve original text and normalize it
    df["review_text"] = df["review_text"].astype("string")

    df["cleaned_text"] = df["review_text"].apply(
        clean_text
    )

    # Remove unusable text
    df = df[
        df["cleaned_text"].str.len() > 0
    ].copy()

    after_text_removal = len(df)

    # Convert rating to numeric
    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    # Flag valid ratings
    df["valid_rating"] = (
        df["rating"].between(1, 5)
        & (df["rating"] % 1 == 0)
    )

    # Flag invalid or missing ratings
    df["invalid_rating"] = ~df["valid_rating"]

    # Duplicate review ID detection within brand
    df["duplicate_id"] = df.duplicated(
        subset=["brand", "review_id"],
        keep="first"
    )

    # Repeated text detection within brand
    df["repeated_text"] = df.duplicated(
        subset=["brand", "cleaned_text"],
        keep="first"
    )

    # Review length
    df["review_length"] = (
        df["cleaned_text"].str.len()
    )

    # Flag very short reviews, but retain them
    df["short_review"] = (
        df["review_length"] < 5
    )

    # Flag records for audit
    df["is_usable"] = (
        ~df["duplicate_id"]
        & df["valid_rating"]
    )

    # Cleaning summary
    summary = {
        "initial_records": initial_count,
        "removed_empty_text": (
            initial_count - after_text_removal
        ),
        "duplicate_ids": int(df["duplicate_id"].sum()),
        "repeated_texts": int(df["repeated_text"].sum()),
        "invalid_ratings": int(df["invalid_rating"].sum()),
        "short_reviews": int(df["short_review"].sum()),
        "final_records": len(df),
        "usable_records": int(df["is_usable"].sum())
    }

    return df, summary


# ----------------------------------
# 5. MAIN EXECUTION
# ----------------------------------

def main():

    print("Loading datasets...")

    raw_df = load_datasets()

    print("\nCombined dataset shape:")
    print(raw_df.shape)

    print("\nCleaning datasets...")

    cleaned_df, summary = clean_dataset(raw_df)

    # Export complete cleaned data, including audit flags
    output_path = (
        PROCESSED_DIR / "combined_reviews.csv"
    )

    cleaned_df.to_csv(
        output_path,
        index=False
    )

    # Export cleaning audit
    summary_df = pd.DataFrame([summary])

    summary_path = (
        PROCESSED_DIR / "cleaning_report.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # Brand-level summary
    brand_summary = (
        cleaned_df.groupby("brand")
        .agg(
            total_reviews=("review_id", "count"),
            average_rating=("rating", "mean"),
            usable_reviews=("is_usable", "sum"),
            repeated_texts=("repeated_text", "sum")
        )
        .reset_index()
    )

    brand_summary.to_csv(
        PROCESSED_DIR / "brand_summary.csv",
        index=False
    )

    print("\nCLEANING COMPLETED!")

    print("\nCleaning Summary:")
    print(summary_df.to_string(index=False))

    print("\nBrand Summary:")
    print(brand_summary.to_string(index=False))

    print("\nSaved files:")
    print(output_path)
    print(summary_path)
    print(PROCESSED_DIR / "brand_summary.csv")


if __name__ == "__main__":
    main()
