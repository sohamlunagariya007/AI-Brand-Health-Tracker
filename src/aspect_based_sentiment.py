
import pandas as pd
import re
from pathlib import Path
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

INPUT_FILE = Path("reports/sentiment/sentiment_results.csv")

OUTPUT_DIR = Path("reports/absa")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

analyzer = SentimentIntensityAnalyzer()

# -----------------------------------------
# 2. ASPECT KEYWORDS
# -----------------------------------------

ASPECTS = {
    "Delivery": [
        "delivery", "deliver", "late", "fast",
        "delay", "quick", "speed", "rider"
    ],

    "Pricing & Offers": [
        "price", "pricing", "cost", "expensive",
        "cheap", "offer", "discount", "coupon"
    ],

    "Product Quality": [
        "quality", "fresh", "rotten", "damaged",
        "product", "expired", "stale"
    ],

    "Customer Support": [
        "support", "customer service", "help",
        "agent", "executive", "complaint"
    ],

    "Refunds": [
        "refund", "money back", "reimbursement",
        "return", "cancelled", "cancellation"
    ],

    "Order Accuracy": [
        "missing", "wrong item", "incorrect",
        "incomplete", "order accuracy", "item"
    ],

    "App Experience": [
        "app", "application", "interface",
        "crash", "login", "payment", "website"
    ],

    "Availability": [
        "available", "unavailable", "stock",
        "out of stock", "inventory"
    ]
}

# -----------------------------------------
# 3. SENTIMENT CLASSIFICATION
# -----------------------------------------

def classify_sentiment(text):

    score = analyzer.polarity_scores(text)["compound"]

    if score >= 0.05:
        return "positive"

    elif score <= -0.05:
        return "negative"

    return "neutral"


# -----------------------------------------
# 4. ASPECT EXTRACTION
# -----------------------------------------

def extract_aspects(review):

    results = []

    if pd.isna(review):
        return results

    # Split review into sentences
    sentences = re.split(
        r'(?<=[.!?])\s+',
        str(review)
    )

    for sentence in sentences:

        sentence_lower = sentence.lower()

        for aspect, keywords in ASPECTS.items():

            matched = any(
                re.search(
                    r'(?<!\w)' + re.escape(keyword) + r'(?!\w)',
                    sentence_lower
                )
                for keyword in keywords
            )

            if matched:

                sentiment = classify_sentiment(sentence)

                results.append({
                    "aspect": aspect,
                    "evidence": sentence.strip(),
                    "aspect_sentiment": sentiment
                })

    return results


# -----------------------------------------
# 5. LOAD DATA
# -----------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = ["brand", "review_id", "review_text"]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}. "
        f"Available columns: {df.columns.tolist()}"
    )

print("Dataset loaded successfully!")
print("Total reviews:", len(df))


# -----------------------------------------
# 6. PROCESS REVIEWS
# -----------------------------------------

results = []

for index, row in df.iterrows():

    aspects_found = extract_aspects(row["review_text"])

    for aspect_data in aspects_found:

        results.append({
            "brand": row["brand"],
            "review_id": row["review_id"],
            "review_text": row["review_text"],
            **aspect_data
        })

    if (index + 1) % 2000 == 0:
        print(f"Processed {index + 1} reviews")


# -----------------------------------------
# 7. SAVE ASPECT RESULTS
# -----------------------------------------

aspect_df = pd.DataFrame(results)

if aspect_df.empty:
    print("No aspects were detected. Check your keywords and input data.")
    raise SystemExit

aspect_file = OUTPUT_DIR / "aspect_sentiment_results.csv"

aspect_df.to_csv(
    aspect_file,
    index=False
)


# -----------------------------------------
# 8. BRAND-WISE ASPECT SUMMARY
# -----------------------------------------

summary = (
    aspect_df.groupby(
        ["brand", "aspect", "aspect_sentiment"]
    )
    .size()
    .reset_index(name="count")
)

summary.to_csv(
    OUTPUT_DIR / "brand_aspect_summary.csv",
    index=False
)


# -----------------------------------------
# 9. IDENTIFY BRAND PAIN POINTS
# -----------------------------------------

pain_points = (
    aspect_df[
        aspect_df["aspect_sentiment"] == "negative"
    ]
    .groupby(["brand", "aspect"])
    .size()
    .reset_index(name="negative_mentions")
    .sort_values(
        ["brand", "negative_mentions"],
        ascending=[True, False]
    )
)

pain_points.to_csv(
    OUTPUT_DIR / "brand_pain_points.csv",
    index=False
)


# -----------------------------------------
# 10. FINAL REPORT
# -----------------------------------------

print("\nASPECT SENTIMENT SUMMARY")
print(summary.to_string(index=False))

print("\nBRAND PAIN POINTS")
print(pain_points.to_string(index=False))

print("\nABSA COMPLETED SUCCESSFULLY!")
print("Reports saved inside:", OUTPUT_DIR)
