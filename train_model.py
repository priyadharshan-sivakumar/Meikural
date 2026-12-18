
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

DATA_FILE = Path("data/processed/signova_sequences.npz")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "signova_svm.pkl"

print("SIGNOVA - FIRST MODEL TRAINING")
print("=" * 50)

# Load prepared sequences
data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]
splits = data["splits"]

# Separate training, validation and testing data
X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_val = X[splits == "validation"]
y_val = y[splits == "validation"]

X_test = X[splits == "test"]
y_test = y[splits == "test"]

print("\nDATASET SHAPES")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# Flatten each sequence:
# (30 frames, 128 features) -> 3840 features
X_train = X_train.reshape(len(X_train), -1)
X_val = X_val.reshape(len(X_val), -1)
X_test = X_test.reshape(len(X_test), -1)

print("\nFeatures per video:", X_train.shape[1])

# Build a lightweight SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# Train only on training data
print("\nTraining SIGNOVA SVM model...")
model.fit(X_train, y_train)

print("Training completed!")

# Evaluate validation data
val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(y_val, val_predictions)

print("\nVALIDATION RESULTS")
print("Accuracy:", round(val_accuracy * 100, 2), "%")

# Evaluate the held-out test data
test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

print("\nFINAL TEST RESULTS")
print("Accuracy:", round(test_accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# Save the trained pipeline
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_FILE)

print("\nModel saved at:", MODEL_FILE.resolve())
print("\nSIGNOVA MODEL TRAINING COMPLETED!")
