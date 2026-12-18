
import numpy as np
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import confusion_matrix

DATA_FILE = Path("data/processed/signova_sequences.npz")
MODEL_FILE = Path("models/signova_svm.pkl")

print("SIGNOVA - MODEL ERROR ANALYSIS")
print("=" * 50)

# Load data and model
data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]
splits = data["splits"]
paths = data["video_paths"]

model = joblib.load(MODEL_FILE)

# Select only unseen test videos
mask = splits == "test"

X_test = X[mask]
y_test = y[mask]
test_paths = paths[mask]

# Flatten sequences as done during training
X_test = X_test.reshape(len(X_test), -1)

# Predict
predictions = model.predict(X_test)

# Show individual predictions
results = pd.DataFrame({
    "video": test_paths,
    "actual": y_test,
    "predicted": predictions
})

results["correct"] = (
    results["actual"] == results["predicted"]
)

print("\n1. INDIVIDUAL TEST PREDICTIONS")
print(
    results[
        ["actual", "predicted", "correct"]
    ].to_string(index=False)
)

print("\n2. CORRECT PREDICTIONS PER SIGN")

summary = results.groupby("actual").agg(
    correct=("correct", "sum"),
    total=("correct", "count")
)

summary["accuracy_percent"] = (
    summary["correct"] / summary["total"] * 100
).round(2)

print(summary.to_string())

print("\n3. MOST COMMON CONFUSIONS")

wrong = results[~results["correct"]]

if len(wrong) > 0:
    confusion = (
        wrong.groupby(["actual", "predicted"])
        .size()
        .sort_values(ascending=False)
    )

    print(confusion.head(15).to_string())
else:
    print("No incorrect predictions!")

print("\nDIAGNOSTIC COMPLETED!")
