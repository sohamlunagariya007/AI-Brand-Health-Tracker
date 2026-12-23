
import pandas as pd
import re
from pathlib import Path
from collections import Counter

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

INPUT_FILE = Path(
    "reports/advanced_nlp/multilingual_absa_results.csv"
)

OUTPUT_DIR = Path("reports/advanced_nlp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 2. PAIN POINT KEYWORDS
# -----------------------------------------

PAIN_POINTS = {
    "Late Delivery": [
        "late delivery", "delayed delivery",
        "delivery late", "too late", "waited long",
        "delivery delay"
    ],

    "Refund Problems": [
        "refund", "money back", "not refunded",
        "refund pending", "refund delay"
    ],

    "Poor Customer Support": [
        "customer support", "customer service",
        "no response", "not responding",
        "support team", "complaint"
    ],

    "Missing Items": [
        "missing item", "items missing",
        "product missing", "not received",
        "incomplete order"
    ],

    "Wrong Items": [
        "wrong item", "incorrect item",
        "wrong product", "different product"
    ],

    "High Prices": [
        "expensive", "high price",
        "too costly", "overpriced"
    ],

    "Poor Product Quality": [
        "bad quality", "poor quality",
        "damaged product", "rotten",
        "expired product", "stale"
    ],

    "App Problems": [
        "app crash", "app not working",
        "payment failed", "login problem",
        "application issue"
    ],

    "Stock Availability": [
        "out of stock", "not available",
        "unavailable", "no stock"
    ]
}

# -----------------------------------------
# 3. LOAD DATA
# -----------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required = [
    "brand",
    "review_id",
    "review_text",
    "evidence_sentence",
    "aspect",
    "aspect_sentiment"
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=["evidence_sentence"]).copy()

print("Loaded records:", len(df))

# -----------------------------------------
# 4. EXTRACT PAIN POINTS
# -----------------------------------------

results = []

for _, row in df.iterrows():

    sentence = str(row["evidence_sentence"]).lower()

    for pain_point, keywords in PAIN_POINTS.items():

        matched_keywords = [
            keyword
            for keyword in keywords
            if re.search(
                r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
                sentence
            )
        ]

        if matched_keywords:

            results.append({
                "brand": row["brand"],
                "review_id": row["review_id"],
                "review_text": row["review_text"],
                "evidence_sentence": row["evidence_sentence"],
                "aspect": row["aspect"],
                "aspect_sentiment": row["aspect_sentiment"],
                "pain_point": pain_point,
                "matched_keywords": ", ".join(matched_keywords)
            })

# -----------------------------------------
# 5. CREATE PAIN POINT DATAFRAME
# -----------------------------------------

pain_df = pd.DataFrame(results)

if pain_df.empty:

    print("No pain points detected.")
    raise SystemExit

# -----------------------------------------
# 6. SAVE DETAILED RESULTS
# -----------------------------------------

pain_df.to_csv(
    OUTPUT_DIR / "customer_pain_points_detailed.csv",
    index=False
)

# -----------------------------------------
# 7. BRAND-WISE PAIN POINT SUMMARY
# -----------------------------------------

summary = (
    pain_df.groupby(["brand", "pain_point"])
    .agg(
        mentions=("review_id", "count"),
        unique_reviews=("review_id", "nunique")
    )
    .reset_index()
)

summary = summary.sort_values(
    ["brand", "unique_reviews"],
    ascending=[True, False]
)

summary.to_csv(
    OUTPUT_DIR / "customer_pain_point_summary.csv",
    index=False
)

# -----------------------------------------
# 8. COMPETITIVE PAIN POINT COMPARISON
# -----------------------------------------

comparison = summary.pivot(
    index="pain_point",
    columns="brand",
    values="unique_reviews"
).fillna(0)

comparison.to_csv(
    OUTPUT_DIR / "competitive_pain_point_comparison.csv"
)

# -----------------------------------------
# 9. TOP PAIN POINTS
# -----------------------------------------

top_pain_points = (
    summary.sort_values(
        "unique_reviews",
        ascending=False
    )
    .groupby("brand")
    .head(5)
)

top_pain_points.to_csv(
    OUTPUT_DIR / "top_5_brand_pain_points.csv",
    index=False
)

# -----------------------------------------
# 10. DISPLAY RESULTS
# -----------------------------------------

print("\nBRAND-WISE PAIN POINT SUMMARY")
print(summary.to_string(index=False))

print("\nCOMPETITIVE PAIN POINT COMPARISON")
print(comparison.to_string())

print("\nTOP 5 PAIN POINTS BY BRAND")
print(top_pain_points.to_string(index=False))

print("\nTOTAL PAIN POINT MENTIONS:", len(pain_df))

print("\nCUSTOMER PAIN POINT MINING COMPLETED!")
print("Reports saved inside:", OUTPUT_DIR)
