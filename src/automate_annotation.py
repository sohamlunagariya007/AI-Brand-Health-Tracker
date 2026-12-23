
import pandas as pd
from pathlib import Path

# -----------------------------------------
# 1. FILE PATHS
# -----------------------------------------

INPUT_FILE = Path(
    "reports/evaluation/manual_validation_sample.csv"
)

OUTPUT_DIR = Path("reports/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "annotation_worklist.csv"

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "brand",
    "review_id",
    "review_text",
    "vader_sentiment",
    "transformer_sentiment",
    "transformer_confidence"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# -----------------------------------------
# 3. NORMALIZE PREDICTIONS
# -----------------------------------------

df["vader_sentiment"] = (
    df["vader_sentiment"].astype(str).str.strip().str.capitalize()
)

df["transformer_sentiment"] = (
    df["transformer_sentiment"].astype(str).str.strip().str.capitalize()
)

df["transformer_confidence"] = pd.to_numeric(
    df["transformer_confidence"],
    errors="coerce"
)

# -----------------------------------------
# 4. GENERATE AI SUGGESTIONS
# -----------------------------------------

df["ai_suggested_label"] = df["transformer_sentiment"]

df["model_agreement"] = (
    df["vader_sentiment"] == df["transformer_sentiment"]
)

df["annotation_status"] = "AI_SUGGESTED"

# Disagreement or low confidence requires review
review_mask = (
    (~df["model_agreement"])
    | (df["transformer_confidence"] < 0.70)
    | (df["transformer_confidence"].isna())
)

df.loc[review_mask, "annotation_status"] = "NEEDS_REVIEW"

# -----------------------------------------
# 5. SELECT 30 RANDOM AGREEMENT CASES
# -----------------------------------------

agreement_cases = df[
    df["model_agreement"]
    & (df["transformer_confidence"] >= 0.70)
]

random_review = agreement_cases.sample(
    n=min(30, len(agreement_cases)),
    random_state=42
)

df.loc[
    random_review.index,
    "annotation_status"
] = "RANDOM_VERIFICATION"

# -----------------------------------------
# 6. ADD HUMAN VERIFICATION COLUMNS
# -----------------------------------------

df["human_sentiment"] = ""
df["verified"] = False
df["annotator_notes"] = ""

# -----------------------------------------
# 7. SAVE WORKLIST
# -----------------------------------------

columns = [
    "brand",
    "review_id",
    "review_text",
    "vader_sentiment",
    "transformer_sentiment",
    "transformer_confidence",
    "model_agreement",
    "ai_suggested_label",
    "annotation_status",
    "human_sentiment",
    "verified",
    "annotator_notes"
]

df[columns].to_csv(OUTPUT_FILE, index=False)

# -----------------------------------------
# 8. PRINT SUMMARY
# -----------------------------------------

print("\nANNOTATION WORKLIST CREATED")

print("\nAnnotation status:")
print(df["annotation_status"].value_counts())

print("\nModel agreement:")
print(df["model_agreement"].value_counts())

print("\nTotal reviews:", len(df))

print("\nSaved at:", OUTPUT_FILE)
