
import pandas as pd
from pathlib import Path

# ------------------------------------------------
# 1. FILE PATHS
# ------------------------------------------------

VADER_FILE = Path("reports/sentiment/sentiment_results.csv")

TRANSFORMER_FILE = Path(
    "reports/sentiment/transformer_sentiment_results.csv"
)

OUTPUT_DIR = Path("reports/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "manual_validation_sample.csv"

# ------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------

vader = pd.read_csv(VADER_FILE)
transformer = pd.read_csv(TRANSFORMER_FILE)

print("VADER columns:", vader.columns.tolist())
print("Transformer columns:", transformer.columns.tolist())

# ------------------------------------------------
# 3. VERIFY REQUIRED COLUMNS
# ------------------------------------------------

vader_required = [
    "brand", "review_id", "review_text", "sentiment"
]

transformer_required = [
    "brand", "review_id",
    "transformer_sentiment", "transformer_confidence"
]

for column in vader_required:
    if column not in vader.columns:
        raise ValueError(f"Missing {column} in VADER file")

for column in transformer_required:
    if column not in transformer.columns:
        raise ValueError(f"Missing {column} in Transformer file")

# ------------------------------------------------
# 4. SELECT REQUIRED COLUMNS
# ------------------------------------------------

vader = vader[vader_required].copy()

transformer = transformer[transformer_required].copy()

vader.rename(
    columns={"sentiment": "vader_sentiment"},
    inplace=True
)

# ------------------------------------------------
# 5. MERGE BOTH MODELS
# ------------------------------------------------

data = pd.merge(
    vader,
    transformer,
    on=["brand", "review_id"],
    how="inner",
    validate="one_to_one"
)

print("\nMerged records:", len(data))

# ------------------------------------------------
# 6. REMOVE REPEATED REVIEW TEXT
# ------------------------------------------------

data = data.drop_duplicates(
    subset=["brand", "review_text"]
)

# ------------------------------------------------
# 7. SELECT 50 REVIEWS PER BRAND
# ------------------------------------------------

samples = []

for brand in ["Blinkit", "Instamart", "Zepto"]:

    brand_data = data[data["brand"] == brand]

    if len(brand_data) < 50:
        raise ValueError(
            f"Only {len(brand_data)} unique reviews found for {brand}"
        )

    selected = brand_data.sample(
        n=50,
        random_state=42
    )

    samples.append(selected)

sample = pd.concat(
    samples,
    ignore_index=True
)

# ------------------------------------------------
# 8. ADD HUMAN LABEL COLUMN
# ------------------------------------------------

sample["human_sentiment"] = ""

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

# ------------------------------------------------
# 9. SAVE FILE
# ------------------------------------------------

sample.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nREVIEWS SELECTED PER BRAND")
print(sample.groupby("brand").size())

print("\nTOTAL REVIEWS:", len(sample))

print("\nFILE SAVED:", OUTPUT_FILE)

print("\nVALIDATION SAMPLE CREATED SUCCESSFULLY!")
