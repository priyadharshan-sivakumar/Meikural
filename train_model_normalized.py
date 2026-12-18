
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# File paths
DATA_FILE = Path(
    "data/processed/signova_sequences_normalized.npz"
)

MODEL_FILE = Path(
    "models/signova_svm_normalized.pkl"
)

print("SIGNOVA - MODEL 2 TRAINING")
print("=" * 45)

# Load normalized dataset
data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]
splits = data["splits"]

print("Dataset shape:", X.shape)
print("Total videos:", len(X))
print("Number of classes:", len(np.unique(y)))

# Flatten each video sequence
# 30 frames x 128 features = 3840 features
X = X.reshape(X.shape[0], -1)

# Create train, validation and test sets
train_mask = splits == "train"
val_mask = splits == "validation"
test_mask = splits == "test"

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nDATA SPLIT")
print("Training videos:", len(X_train))
print("Validation videos:", len(X_val))
print("Testing videos:", len(X_test))

# Build SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight="balanced"
    ))
])

# Train
print("\nTraining normalized SVM model...")

model.fit(X_train, y_train)

print("Training completed!")

# Validation evaluation
val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(
    y_val,
    val_predictions
)

print("\nVALIDATION ACCURACY")
print(f"{val_accuracy * 100:.2f}%")

# Test evaluation
test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\nTEST ACCURACY")
print(f"{test_accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
classes = np.unique(y)

print("Class order:", classes.tolist())

print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=classes
    )
)

# Save trained model
joblib.dump(model, MODEL_FILE)

print("\nModel saved:", MODEL_FILE.resolve())
print("\nMODEL 2 TRAINING COMPLETED!")
