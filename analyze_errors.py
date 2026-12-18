import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, accuracy_score

CSV_PATH = Path("data/processed/detected_model_test_predictions.csv")

def main():
    if not CSV_PATH.exists():
        print(f"ERROR: Could not find {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    print("Columns found:", list(df.columns))

    # Automatically detect true and predicted label columns
    true_col = next((c for c in df.columns if "true" in c.lower() or "actual" in c.lower()), None)
    pred_col = next((c for c in df.columns if "pred" in c.lower()), None)

    if not true_col or not pred_col:
        print("Could not auto-detect label columns. First 5 rows:")
        print(df.head())
        return

    y_true = df[true_col]
    y_pred = df[pred_col]

    acc = accuracy_score(y_true, y_pred) * 100
    print(f"\nOverall Test Accuracy: {acc:.2f}% ({(y_true == y_pred).sum()}/{len(df)})\n")

    print("=== TOP 10 MOST PREDICTED CLASSES (Checking for bias) ===")
    print(y_pred.value_counts().head(10).to_string())

    print("\n=== TOP CONFUSED PAIRS (Actual -> Predicted) ===")
    errors = df[y_true != y_pred]
    confused_pairs = (
        errors.groupby([true_col, pred_col])
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
    )
    print(confused_pairs.head(15).to_string(index=False))

    print("\n=== PER-CLASS CLASSIFICATION REPORT ===")
    print(classification_report(y_true, y_pred, zero_division=0))

if __name__ == "__main__":
    main()