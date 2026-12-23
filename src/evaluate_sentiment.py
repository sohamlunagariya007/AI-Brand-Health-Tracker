
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# File paths
INPUT_FILE = Path("reports/evaluation/annotation_worklist.csv")
OUTPUT_DIR = Path("reports/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load annotations
df = pd.read_csv(INPUT_FILE)

# Convert verified values safely
df["verified"] = (
    df["verified"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

# Keep only manually verified reviews
df = df[
    (df["verified"]) &
    (df["human_sentiment"].notna())
].copy()

# Normalize labels
valid_labels = ["positive", "neutral", "negative"]

for col in [
    "human_sentiment",
    "vader_sentiment",
    "transformer_sentiment"
]:
    df[col] = df[col].astype(str).str.lower().str.strip()

df = df[
    df["human_sentiment"].isin(valid_labels)
]

if df.empty:
    print("No verified human labels found!")
    print("Please annotate reviews in annotation_worklist.csv first.")
    raise SystemExit

# Evaluate each model
results = []

for model in ["vader_sentiment", "transformer_sentiment"]:

    y_true = df["human_sentiment"]
    y_pred = df[model]

    print("\n" + "=" * 55)
    print(f"MODEL: {model.upper()}")
    print("=" * 55)

    accuracy = accuracy_score(y_true, y_pred)

    print("Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=valid_labels,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=valid_labels
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=valid_labels,
        output_dict=True,
        zero_division=0
    )

    results.append({
        "model": model,
        "accuracy": accuracy,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"]
    })

# Save comparison
comparison = pd.DataFrame(results)

output_file = OUTPUT_DIR / "model_evaluation_comparison.csv"
comparison.to_csv(output_file, index=False)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nEvaluation saved to:", output_file)
print("EVALUATION COMPLETED!")
