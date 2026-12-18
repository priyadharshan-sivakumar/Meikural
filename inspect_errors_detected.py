
import numpy as np
import pickle
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix

DATA_FILE = Path(
    "data/processed/signova_sequences_detected.npz"
)

MODEL_FILE = Path(
    "models/signova_svm_detected.pkl"
)

print("SIGNOVA - PREDICTION ERROR ANALYSIS")
print("=" * 55)

# Load dataset
data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]
splits = data["splits"]
video_paths = data["video_paths"]

# Select test data
test_mask = splits == "test"

X_test = X[test_mask]
y_test = y[test_mask]
test_paths = video_paths[test_mask]

# Flatten video sequences
X_test = X_test.reshape(len(X_test), -1)

# Load trained model
with open(MODEL_FILE, "rb") as file:
    model = pickle.load(file)

# Predict
predictions = model.predict(X_test)

# Create results table
results = pd.DataFrame({
    "video_path": test_paths,
    "actual": y_test,
    "predicted": predictions
})

results["correct"] = (
    results["actual"] == results["predicted"]
)

# Overall accuracy
accuracy = results["correct"].mean() * 100

print("\nOVERALL TEST ACCURACY")
print("-" * 55)
print(f"Accuracy: {accuracy:.2f}%")
print("Correct:", results["correct"].sum())
print("Incorrect:", (~results["correct"]).sum())

# Show all drink predictions
print("\nDRINK CLASS PREDICTIONS")
print("-" * 55)

drink_results = results[
    results["actual"] == "drink"
]

print(
    drink_results[
        ["actual", "predicted", "correct"]
    ].to_string(index=False)
)

# Find the most common confusions
print("\nMOST COMMON CLASS CONFUSIONS")
print("-" * 55)

errors = results[
    results["correct"] == False
].copy()

confusions = (
    errors.groupby(["actual", "predicted"])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print(confusions.head(15).to_string(index=False))

# Per-class accuracy
print("\nPER-CLASS CORRECT PREDICTIONS")
print("-" * 55)

class_results = (
    results.groupby("actual")
    .agg(
        total=("correct", "count"),
        correct=("correct", "sum")
    )
)

class_results["accuracy_percent"] = (
    class_results["correct"] /
    class_results["total"] * 100
)

print(class_results.round(2).to_string())

# Save detailed results
results.to_csv(
    "data/processed/detected_model_test_predictions.csv",
    index=False
)

print("\nDetailed predictions saved successfully!")
print("File: data/processed/detected_model_test_predictions.csv")
