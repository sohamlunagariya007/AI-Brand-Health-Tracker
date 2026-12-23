
import pandas as pd
from pathlib import Path
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("data/processed/combined_reviews.csv")
OUTPUT_DIR = Path("reports/sentiment")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

df["is_usable"] = (
    df["is_usable"]
    .astype(str)
    .str.lower()
    .map({"true": True, "false": False})
)

df["review_text"] = df["review_text"].fillna("").astype(str)

valid_df = df[df["is_usable"].fillna(False)].copy()

print("Total usable reviews:", len(valid_df))

# --------------------------------------------------
# 3. LOAD TRANSFORMER MODEL
# --------------------------------------------------

print("\nLoading multilingual Transformer model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=-1
)

# --------------------------------------------------
# 4. LABEL MAPPING
# --------------------------------------------------

id2label = {
    int(key): value.lower()
    for key, value in model.config.id2label.items()
}

fallback_mapping = {
    "label_0": "negative",
    "label_1": "neutral",
    "label_2": "positive"
}

def normalize_label(label):
    label = label.lower()

    if label in ["positive", "neutral", "negative"]:
        return label.capitalize()

    if label in fallback_mapping:
        return fallback_mapping[label].capitalize()

    raise ValueError(f"Unknown model label: {label}")

# --------------------------------------------------
# 5. PREDICT SENTIMENT IN BATCHES
# --------------------------------------------------

reviews = valid_df["review_text"].tolist()

all_predictions = []

BATCH_SIZE = 16

print("\nStarting Transformer predictions...")

for start in range(0, len(reviews), BATCH_SIZE):

    batch = reviews[start:start + BATCH_SIZE]

    predictions = sentiment_pipeline(
        batch,
        batch_size=BATCH_SIZE,
        truncation=True,
        max_length=128
    )

    all_predictions.extend(predictions)

    completed = min(start + BATCH_SIZE, len(reviews))

    if completed % 1000 < BATCH_SIZE or completed == len(reviews):
        print(f"Processed {completed}/{len(reviews)} reviews")

# --------------------------------------------------
# 6. ADD PREDICTIONS TO DATAFRAME
# --------------------------------------------------

valid_df["transformer_sentiment"] = [
    normalize_label(prediction["label"])
    for prediction in all_predictions
]

valid_df["transformer_confidence"] = [
    prediction["score"]
    for prediction in all_predictions
]

valid_df.to_csv(
    OUTPUT_DIR / "transformer_sentiment_results.csv",
    index=False
)

# --------------------------------------------------
# 7. BRAND-WISE SUMMARY
# --------------------------------------------------

summary = (
    valid_df.groupby(["brand", "transformer_sentiment"])
    .size()
    .unstack(fill_value=0)
)

for sentiment in ["Positive", "Neutral", "Negative"]:
    if sentiment not in summary.columns:
        summary[sentiment] = 0

summary = summary[
    ["Positive", "Neutral", "Negative"]
]

summary["Total"] = summary.sum(axis=1)

for sentiment in ["Positive", "Neutral", "Negative"]:
    summary[f"{sentiment}_pct"] = (
        summary[sentiment] / summary["Total"] * 100
    ).round(2)

summary.to_csv(
    OUTPUT_DIR / "transformer_brand_summary.csv"
)

# --------------------------------------------------
# 8. PRINT RESULTS
# --------------------------------------------------

print("\nTRANSFORMER BRAND-WISE SENTIMENT")
print(summary.round(2))

print("\nSAMPLE PREDICTIONS")

print(
    valid_df[
        [
            "brand",
            "review_text",
            "rating",
            "transformer_sentiment",
            "transformer_confidence"
        ]
    ].head(15).to_string(index=False)
)

print("\nTRANSFORMER ANALYSIS COMPLETED!")
print("Reports saved inside:", OUTPUT_DIR)
