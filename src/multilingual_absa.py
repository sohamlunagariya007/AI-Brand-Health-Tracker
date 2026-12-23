
import pandas as pd
from pathlib import Path
from transformers import pipeline

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

INPUT_FILE = Path(
    "reports/advanced_nlp/semantic_aspect_results.csv"
)

OUTPUT_DIR = Path("reports/advanced_nlp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

BATCH_SIZE = 32

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "brand",
    "review_id",
    "review_text",
    "evidence_sentence",
    "aspect",
    "similarity_score"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}\n"
        f"Available columns: {df.columns.tolist()}"
    )

df = df.dropna(subset=["evidence_sentence"]).copy()

print("Loaded aspect mentions:", len(df))

if df.empty:
    raise ValueError("No aspect mentions found.")

# -----------------------------------------
# 3. LOAD MULTILINGUAL SENTIMENT MODEL
# -----------------------------------------

print("\nLoading multilingual sentiment model...")

sentiment_model = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    truncation=True
)

print("Sentiment model loaded!")

# -----------------------------------------
# 4. PREDICT SENTIMENT
# -----------------------------------------

sentiments = []
confidences = []

sentences = (
    df["evidence_sentence"]
    .astype(str)
    .tolist()
)

for start in range(0, len(sentences), BATCH_SIZE):

    batch = sentences[start:start + BATCH_SIZE]

    predictions = sentiment_model(
        batch,
        batch_size=BATCH_SIZE,
        truncation=True
    )

    for prediction in predictions:

        label = prediction["label"].lower()
        confidence = float(prediction["score"])

        # Model labels normally map to LABEL_0, LABEL_1,
        # LABEL_2 for negative, neutral and positive.
        label_mapping = {
            "label_0": "negative",
            "label_1": "neutral",
            "label_2": "positive"
        }

        label = label_mapping.get(label, label)

        sentiments.append(label)
        confidences.append(confidence)

    print(
        f"Processed {min(start + BATCH_SIZE, len(sentences))}"
        f" / {len(sentences)} aspect mentions"
    )

# -----------------------------------------
# 5. ADD PREDICTIONS
# -----------------------------------------

df["aspect_sentiment"] = sentiments
df["sentiment_confidence"] = confidences

# -----------------------------------------
# 6. SAVE DETAILED RESULTS
# -----------------------------------------

output_file = (
    OUTPUT_DIR / "multilingual_absa_results.csv"
)

df.to_csv(output_file, index=False)

# -----------------------------------------
# 7. BRAND-WISE ASPECT SUMMARY
# -----------------------------------------

summary = (
    df.groupby(
        ["brand", "aspect", "aspect_sentiment"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for label in ["positive", "neutral", "negative"]:
    if label not in summary.columns:
        summary[label] = 0

summary["total_mentions"] = (
    summary["positive"]
    + summary["neutral"]
    + summary["negative"]
)

summary["negative_rate"] = (
    summary["negative"]
    / summary["total_mentions"]
    * 100
)

summary["positive_rate"] = (
    summary["positive"]
    / summary["total_mentions"]
    * 100
)

summary_file = (
    OUTPUT_DIR / "multilingual_absa_summary.csv"
)

summary.to_csv(summary_file, index=False)

# -----------------------------------------
# 8. DISPLAY RESULTS
# -----------------------------------------

print("\nMULTILINGUAL ABSA SUMMARY")

print(
    summary.to_string(index=False)
)

print("\nTotal aspect mentions:", len(df))

print("\nDetailed results:", output_file)
print("Summary results:", summary_file)

print("\nMULTILINGUAL ABSA COMPLETED!")
