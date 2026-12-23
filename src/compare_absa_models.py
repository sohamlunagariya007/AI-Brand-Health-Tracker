
import pandas as pd
from pathlib import Path

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

VADER_FILE = Path(
    "reports/absa/aspect_sentiment_results.csv"
)

TRANSFORMER_FILE = Path(
    "reports/advanced_nlp/multilingual_absa_results.csv"
)

OUTPUT_DIR = Path("reports/advanced_nlp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------
# 2. LOAD DATA
# -----------------------------------------

for file in [VADER_FILE, TRANSFORMER_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

vader = pd.read_csv(VADER_FILE)
transformer = pd.read_csv(TRANSFORMER_FILE)

print("VADER records:", len(vader))
print("Transformer records:", len(transformer))

# -----------------------------------------
# 3. VALIDATE COLUMNS
# -----------------------------------------

vader_required = [
    "brand",
    "review_id",
    "aspect",
    "aspect_sentiment"
]

transformer_required = [
    "brand",
    "review_id",
    "aspect",
    "aspect_sentiment"
]

for name, data, required in [
    ("VADER", vader, vader_required),
    ("Transformer", transformer, transformer_required)
]:
    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(
            f"{name} file missing columns: {missing}"
        )

# -----------------------------------------
# 4. NORMALIZE DATA
# -----------------------------------------

def normalize(data):

    data = data.copy()

    for col in ["brand", "review_id", "aspect"]:
        data[col] = data[col].astype(str).str.strip()

    data["aspect_sentiment"] = (
        data["aspect_sentiment"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    data = data[
        data["aspect_sentiment"].isin(
            ["positive", "neutral", "negative"]
        )
    ]

    return data


vader = normalize(vader)
transformer = normalize(transformer)

# -----------------------------------------
# 5. AGGREGATE MULTIPLE SENTENCES
# -----------------------------------------

def majority_sentiment(data, model_name):

    counts = (
        data.groupby(
            ["brand", "review_id", "aspect", "aspect_sentiment"]
        )
        .size()
        .reset_index(name="count")
    )

    counts = counts.sort_values(
        ["brand", "review_id", "aspect", "count"],
        ascending=[True, True, True, False]
    )

    result = counts.drop_duplicates(
        ["brand", "review_id", "aspect"]
    )

    result = result[
        ["brand", "review_id", "aspect", "aspect_sentiment"]
    ]

    result = result.rename(
        columns={
            "aspect_sentiment": model_name
        }
    )

    return result


vader_agg = majority_sentiment(vader, "vader_sentiment")

transformer_agg = majority_sentiment(
    transformer,
    "transformer_sentiment"
)

# -----------------------------------------
# 6. MERGE MODEL PREDICTIONS
# -----------------------------------------

comparison = pd.merge(
    vader_agg,
    transformer_agg,
    on=["brand", "review_id", "aspect"],
    how="inner",
    validate="one_to_one"
)

if comparison.empty:
    raise ValueError(
        "No matching review-aspect records found. "
        "Check brand, review_id and aspect values."
    )

comparison["models_agree"] = (
    comparison["vader_sentiment"]
    == comparison["transformer_sentiment"]
)

# -----------------------------------------
# 7. OVERALL AGREEMENT
# -----------------------------------------

overall_agreement = (
    comparison["models_agree"].mean() * 100
)

print("\nOVERALL MODEL AGREEMENT")
print(f"{overall_agreement:.2f}%")

# -----------------------------------------
# 8. BRAND-WISE AGREEMENT
# -----------------------------------------

brand_agreement = (
    comparison.groupby("brand")
    .agg(
        total_comparisons=("models_agree", "count"),
        agreements=("models_agree", "sum")
    )
    .reset_index()
)

brand_agreement["agreement_rate"] = (
    brand_agreement["agreements"]
    / brand_agreement["total_comparisons"]
    * 100
)

brand_agreement.to_csv(
    OUTPUT_DIR / "brand_absa_agreement.csv",
    index=False
)

# -----------------------------------------
# 9. ASPECT-WISE AGREEMENT
# -----------------------------------------

aspect_agreement = (
    comparison.groupby("aspect")
    .agg(
        total_comparisons=("models_agree", "count"),
        agreements=("models_agree", "sum")
    )
    .reset_index()
)

aspect_agreement["agreement_rate"] = (
    aspect_agreement["agreements"]
    / aspect_agreement["total_comparisons"]
    * 100
)

aspect_agreement.to_csv(
    OUTPUT_DIR / "aspect_absa_agreement.csv",
    index=False
)

# -----------------------------------------
# 10. DISAGREEMENT ANALYSIS
# -----------------------------------------

disagreements = comparison[
    comparison["models_agree"] == False
].copy()

disagreements.to_csv(
    OUTPUT_DIR / "absa_model_disagreements.csv",
    index=False
)

# -----------------------------------------
# 11. SAVE FULL COMPARISON
# -----------------------------------------

comparison.to_csv(
    OUTPUT_DIR / "absa_model_comparison.csv",
    index=False
)

# -----------------------------------------
# 12. DISPLAY RESULTS
# -----------------------------------------

print("\nBRAND-WISE AGREEMENT")
print(brand_agreement.to_string(index=False))

print("\nASPECT-WISE AGREEMENT")
print(aspect_agreement.to_string(index=False))

print("\nTOTAL MATCHED RECORDS:", len(comparison))
print("TOTAL DISAGREEMENTS:", len(disagreements))

print("\nFILES SAVED IN:", OUTPUT_DIR)

print("\nABSA MODEL COMPARISON COMPLETED!")
