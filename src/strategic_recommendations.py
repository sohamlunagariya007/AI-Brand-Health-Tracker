
import pandas as pd
from pathlib import Path

# Project paths
INPUT_FILE = Path("reports/advanced_nlp/customer_pain_points_detailed.csv")
OUTPUT_DIR = Path("reports/advanced_nlp")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load pain point data
df = pd.read_csv(INPUT_FILE)

required_columns = [
    "brand",
    "review_id",
    "pain_point",
    "aspect_sentiment"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Keep only negative customer experiences.
# This avoids counting positive mentions as customer problems.
df["aspect_sentiment"] = (
    df["aspect_sentiment"].astype(str).str.lower().str.strip()
)

negative_df = df[df["aspect_sentiment"] == "negative"].copy()

if negative_df.empty:
    raise ValueError(
        "No negative pain-point records found. "
        "Check the aspect_sentiment column."
    )

# Count unique reviews for each brand and pain point
summary = (
    negative_df.groupby(["brand", "pain_point"])
    .agg(
        negative_reviews=("review_id", "nunique"),
        total_mentions=("review_id", "count")
    )
    .reset_index()
)

# Calculate each pain point's share within its brand
brand_totals = (
    negative_df.groupby("brand")["review_id"]
    .nunique()
    .to_dict()
)

summary["brand_negative_reviews"] = (
    summary["brand"].map(brand_totals)
)

summary["review_share_percent"] = (
    summary["negative_reviews"]
    / summary["brand_negative_reviews"]
    * 100
).round(2)

# Sort the most frequent problems first
summary = summary.sort_values(
    ["brand", "negative_reviews"],
    ascending=[True, False]
)

# Business recommendations
recommendations = {
    "Late Delivery": (
        "Improve delivery partner allocation, demand forecasting "
        "and delivery-time predictions."
    ),
    "Refund Problems": (
        "Simplify refund processing, automate refund tracking "
        "and communicate refund status clearly."
    ),
    "Poor Customer Support": (
        "Improve support response times and introduce better "
        "issue-resolution escalation."
    ),
    "Missing Items": (
        "Introduce stronger order-packing verification and "
        "pre-dispatch item checks."
    ),
    "Wrong Items": (
        "Improve barcode scanning and order accuracy checks."
    ),
    "High Prices": (
        "Review pricing competitiveness and communicate offers "
        "and additional charges transparently."
    ),
    "Poor Product Quality": (
        "Strengthen supplier quality checks and product handling."
    ),
    "App Problems": (
        "Improve app stability, checkout reliability and bug testing."
    ),
    "Stock Availability": (
        "Improve inventory forecasting and real-time stock updates."
    )
}

summary["recommended_action"] = (
    summary["pain_point"].map(recommendations)
    .fillna("Investigate this issue and develop a targeted improvement plan.")
)

# Save complete strategic insights
output_file = OUTPUT_DIR / "strategic_recommendations.csv"
summary.to_csv(output_file, index=False)

# Save top 3 priorities for each brand
top_priorities = (
    summary.groupby("brand", group_keys=False)
    .head(3)
)

top_file = OUTPUT_DIR / "top_3_strategic_priorities.csv"
top_priorities.to_csv(top_file, index=False)

print("\nSTRATEGIC RECOMMENDATIONS GENERATED")
print("\nTop 3 priorities for each brand:\n")

for brand in top_priorities["brand"].unique():
    print(f"\n--- {brand} ---")

    brand_data = top_priorities[
        top_priorities["brand"] == brand
    ]

    for _, row in brand_data.iterrows():
        print(
            f"\nPain Point: {row['pain_point']}"
            f"\nNegative Reviews: {row['negative_reviews']}"
            f"\nReview Share: {row['review_share_percent']}%"
            f"\nRecommendation: {row['recommended_action']}"
        )

print("\nFiles saved:")
print(output_file)
print(top_file)
