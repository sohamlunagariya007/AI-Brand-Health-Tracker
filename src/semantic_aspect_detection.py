
import pandas as pd
import numpy as np
import re

from pathlib import Path
from sentence_transformers import SentenceTransformer, util

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

INPUT_FILE = Path(
    "reports/sentiment/sentiment_results.csv"
)

OUTPUT_DIR = Path("reports/advanced_nlp")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Similarity threshold.
# We will tune this after inspecting results.
SIMILARITY_THRESHOLD = 0.38

# -----------------------------------------
# 2. ASPECT DEFINITIONS
# -----------------------------------------

ASPECT_DESCRIPTIONS = {
    "Delivery": (
        "Late delivery, fast delivery, delivery partner, "
        "order arriving late, delivery time and speed."
    ),

    "Pricing & Offers": (
        "High prices, expensive products, discounts, "
        "coupons, promotional offers and extra charges."
    ),

    "Product Quality": (
        "Freshness, damaged products, rotten groceries, "
        "poor quality and expired products."
    ),

    "Customer Support": (
        "Customer service, complaint handling, "
        "support team and lack of assistance."
    ),

    "Refunds": (
        "Money not returned, refund delays, "
        "cancelled order refunds and reimbursement."
    ),

    "Order Accuracy": (
        "Missing items, wrong products, incomplete orders "
        "and incorrect items delivered."
    ),

    "App Experience": (
        "Mobile application problems, crashes, login issues, "
        "payment failures and poor user interface."
    ),

    "Availability": (
        "Products unavailable, items out of stock, "
        "limited inventory and product availability."
    )
}

# -----------------------------------------
# 3. LOAD DATA
# -----------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "brand",
    "review_id",
    "review_text"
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

df = df.dropna(subset=["review_text"]).copy()

print("Dataset loaded:", len(df), "reviews")

# -----------------------------------------
# 4. LOAD MULTILINGUAL MODEL
# -----------------------------------------

print("\nLoading multilingual sentence transformer...")

model = SentenceTransformer(MODEL_NAME)

aspect_names = list(ASPECT_DESCRIPTIONS.keys())

aspect_descriptions = list(
    ASPECT_DESCRIPTIONS.values()
)

aspect_embeddings = model.encode(
    aspect_descriptions,
    convert_to_tensor=True,
    normalize_embeddings=True
)

print("Semantic model loaded successfully!")

# -----------------------------------------
# 5. SPLIT REVIEWS INTO SENTENCES
# -----------------------------------------

def split_sentences(review):

    review = str(review).strip()

    sentences = re.split(
        r"(?<=[.!?])\s+",
        review
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) > 3
    ]

# -----------------------------------------
# 6. SEMANTIC ASPECT DETECTION
# -----------------------------------------

results = []

for index, row in enumerate(df.itertuples(index=False), start=1):

    sentences = split_sentences(row.review_text)

    if not sentences:
        continue

    sentence_embeddings = model.encode(
        sentences,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    similarity_matrix = util.cos_sim(
        sentence_embeddings,
        aspect_embeddings
    )

    for sentence_index, sentence in enumerate(sentences):

        scores = similarity_matrix[sentence_index]

        best_index = int(scores.argmax())

        best_score = float(scores[best_index])

        if best_score >= SIMILARITY_THRESHOLD:

            results.append({
                "brand": row.brand,
                "review_id": row.review_id,
                "review_text": row.review_text,
                "evidence_sentence": sentence,
                "aspect": aspect_names[best_index],
                "similarity_score": round(best_score, 4)
            })

    if index % 1000 == 0:
        print(f"Processed {index} reviews")

# -----------------------------------------
# 7. SAVE RESULTS
# -----------------------------------------

result_df = pd.DataFrame(results)

output_file = (
    OUTPUT_DIR / "semantic_aspect_results.csv"
)

result_df.to_csv(
    output_file,
    index=False
)

print("\nSEMANTIC ASPECT DETECTION SUMMARY")

if not result_df.empty:

    print(
        result_df.groupby(
            ["brand", "aspect"]
        ).size().unstack(fill_value=0)
    )

else:
    print("No aspects detected. Consider lowering the threshold.")

print("\nTotal aspect mentions:", len(result_df))

print("\nSaved:", output_file)

print("\nSEMANTIC ASPECT DETECTION COMPLETED!")
