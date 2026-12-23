
import pandas as pd
from pathlib import Path

# Input files
VADER_FILE = Path("reports/sentiment/sentiment_results.csv")
TRANSFORMER_FILE = Path(
    "reports/sentiment/transformer_sentiment_results.csv"
)

# Output file
OUTPUT_DIR = Path("reports/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "manual_validation_sample.csv"

# Load model results
vader = pd.read_csv(VADER_FILE)
transformer = pd.read_csv(TRANSFORMER_FILE)

# Keep only the required columns
vader = vader[
    ["brand", "review_id", "review_text", "sentiment"]
].rename(columns={"sentiment": "vader_sentiment"})

transformer = transformer[
    [
        "brand",
        "review_id",
        "transformer_sentiment",
        "transformer_confidence"
    ]
]

# Merge predictions using brand and review ID
data = vader.merge(
    transformer,
    on=["brand", "review_id"],
    how="inner"
)

# Remove duplicate review text within each brand
data = data.drop_duplicates(
    subset=["brand", "review_text"]
)

# Select 50 reviews from each brand
sample = (
    data.groupby("brand", group_keys=False)
    .apply(
        lambda group: group.sample(
            n=min(50, len(group)),
            random_state=42
        )
    )
    .reset_index(drop=True)
)

# Add an empty column for human labels
sample["human_sentiment"] = ""

# Arrange columns
sample = sample[
    [
        "brand",
        "review_id",
        "review_text",
        "vader_sentiment",
        "transformer_sentiment",
        "transformer_confidence",
        "human_sentiment"
    ]
]

sample.to_csv(OUTPUT_FILE, index=False)

print("VALIDATION SAMPLE CREATED")
print("\nReviews selected per brand:")
print(sample.groupby("brand").size())

print("\nTotal reviews:", len(sample))
print("\nSaved at:", OUTPUT_FILE)
print("VADER columns:")
print(vader.columns.tolist())

print("\nTRANSFORMER columns:")
print(transformer.columns.tolist())