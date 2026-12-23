
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

INPUT_FILE = Path(
    "reports/evaluation/manual_validation_sample.csv"
)

OUTPUT_DIR = Path("reports/evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]

# Load manually labelled data
df = pd.read_csv(INPUT_FILE)

# Normalize labels
for column in [
    "human_sentiment",
    "vader_sentiment",
    "transformer_sentiment"
]:
    df[column] = df[column].astype(str).str.strip().str.capitalize()

# Exclude unclear or missing human labels
valid_labels = df["human_sentiment"].isin(LABELS)
evaluation_df = df[valid_labels].copy()

print("Total sampled reviews:", len(df))
print("Reviews evaluated:", len(evaluation_df))
print("Reviews excluded:", len(df) - len(evaluation_df))

if len(evaluation_df) == 0:
    raise ValueError("No valid human labels found.")

results = []

models = {
    "VADER": "vader_sentiment",
    "Transformer": "transformer_sentiment"
}

for model_name, prediction_column in models.items():

    y_true = evaluation_df["human_sentiment"]
    y_pred = evaluation_df[prediction_column]

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Macro_Precision": round(precision, 4),
        "Macro_Recall": round(recall, 4),
        "Macro_F1": round(f1, 4)
    })

    # Save detailed classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_classification_report.csv"
    )

    # Save confusion matrix
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{label}" for label in LABELS],
        columns=[f"Predicted_{label}" for label in LABELS]
    )

    matrix_df.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_confusion_matrix.csv"
    )

# Compare models
comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL PERFORMANCE COMPARISON")
print(comparison.to_string(index=False))

print("\nEVALUATION COMPLETED!")
print("Reports saved inside:", OUTPUT_DIR)
