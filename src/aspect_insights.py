
import pandas as pd
from pathlib import Path

# ---------------------------------------
# 1. FILE CONFIGURATION
# ---------------------------------------

INPUT_FILE = Path(
    "reports/absa/aspect_sentiment_results.csv"
)

OUTPUT_DIR = Path("reports/absa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required = [
    "brand",
    "aspect",
    "aspect_sentiment"
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Normalize labels
df["brand"] = df["brand"].astype(str).str.strip()
df["aspect"] = df["aspect"].astype(str).str.strip()
df["aspect_sentiment"] = (
    df["aspect_sentiment"].astype(str).str.lower().str.strip()
)

valid_labels = ["positive", "neutral", "negative"]

df = df[df["aspect_sentiment"].isin(valid_labels)].copy()

# ---------------------------------------
# 2. ASPECT SENTIMENT DISTRIBUTION
# ---------------------------------------

distribution = (
    df.groupby(
        ["brand", "aspect", "aspect_sentiment"]
    )
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for label in valid_labels:
    if label not in distribution.columns:
        distribution[label] = 0

distribution["total_mentions"] = (
    distribution["positive"]
    + distribution["neutral"]
    + distribution["negative"]
)

distribution["negative_rate"] = (
    distribution["negative"]
    / distribution["total_mentions"]
    * 100
)

distribution["positive_rate"] = (
    distribution["positive"]
    / distribution["total_mentions"]
    * 100
)

distribution["neutral_rate"] = (
    distribution["neutral"]
    / distribution["total_mentions"]
    * 100
)

distribution.to_csv(
    OUTPUT_DIR / "aspect_sentiment_distribution.csv",
    index=False
)

# ---------------------------------------
# 3. BRAND-WISE PAIN POINT RANKING
# ---------------------------------------

pain_points = distribution[
    [
        "brand",
        "aspect",
        "total_mentions",
        "negative",
        "negative_rate"
    ]
].copy()

pain_points = pain_points.sort_values(
    ["brand", "negative_rate", "negative"],
    ascending=[True, False, False]
)

pain_points.to_csv(
    OUTPUT_DIR / "brand_pain_point_ranking.csv",
    index=False
)

# ---------------------------------------
# 4. COMPETITIVE ASPECT COMPARISON
# ---------------------------------------

comparison = distribution.pivot(
    index="aspect",
    columns="brand",
    values="negative_rate"
).reset_index()

comparison.to_csv(
    OUTPUT_DIR / "competitive_aspect_comparison.csv",
    index=False
)

# ---------------------------------------
# 5. IDENTIFY BEST AND WORST BRAND
# ---------------------------------------

best_worst = []

for aspect in distribution["aspect"].unique():

    aspect_data = distribution[
        distribution["aspect"] == aspect
    ].copy()

    # Avoid ranking aspects with very few mentions
    eligible = aspect_data[
        aspect_data["total_mentions"] >= 10
    ]

    if eligible.empty:
        continue

    best = eligible.loc[
        eligible["negative_rate"].idxmin()
    ]

    worst = eligible.loc[
        eligible["negative_rate"].idxmax()
    ]

    best_worst.append({
        "aspect": aspect,
        "best_brand": best["brand"],
        "best_negative_rate": round(
            best["negative_rate"], 2
        ),
        "worst_brand": worst["brand"],
        "worst_negative_rate": round(
            worst["negative_rate"], 2
        )
    })

best_worst_df = pd.DataFrame(best_worst)

best_worst_df.to_csv(
    OUTPUT_DIR / "best_worst_brand_by_aspect.csv",
    index=False
)

# ---------------------------------------
# 6. PRINT RESULTS
# ---------------------------------------

print("\nASPECT SENTIMENT DISTRIBUTION")
print(distribution.to_string(index=False))

print("\nBRAND PAIN POINT RANKING")
print(pain_points.to_string(index=False))

print("\nCOMPETITIVE ASPECT COMPARISON")
print(comparison.to_string(index=False))

print("\nBEST AND WORST BRAND BY ASPECT")
print(best_worst_df.to_string(index=False))

print("\nASPECT INTELLIGENCE COMPLETED!")
print("Reports saved inside:", OUTPUT_DIR)
