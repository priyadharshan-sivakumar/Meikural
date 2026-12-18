
import numpy as np
import pickle

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

DATA_FILE = Path(
    "data/processed/signova_sequences_detected.npz"
)

MODEL_FILE = Path(
    "models/signova_svm_detected.pkl"
)

print("SIGNOVA - DETECTED-FRAME SVM TRAINING")
print("=" * 55)

# Load the new sequence dataset
data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]
splits = data["splits"]

print("Dataset shape:", X.shape)
print("Number of classes:", len(np.unique(y)))

# Separate train, validation and test data
X_train = X[splits == "train"]
y_train = y[splits == "train"]

X_val = X[splits == "validation"]
y_val = y[splits == "validation"]

X_test = X[splits == "test"]
y_test = y[splits == "test"]

print("\nDATA SPLIT")
print("-" * 55)

print("Training videos:", len(X_train))
print("Validation videos:", len(X_val))
print("Testing videos:", len(X_test))

# Flatten each video sequence
X_train = X_train.reshape(len(X_train), -1)
X_val = X_val.reshape(len(X_val), -1)
X_test = X_test.reshape(len(X_test), -1)

print("\nFlattened feature count:", X_train.shape[1])

# Build the SVM pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1,
        gamma="scale",
        class_weight="balanced"
    ))
])

# Train model
print("\nTraining SVM model...")

model.fit(X_train, y_train)

print("Training completed!")

# Validation evaluation
val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(
    y_val,
    val_predictions
)

# Test evaluation
test_predictions = model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\nMODEL PERFORMANCE")
print("=" * 55)

print(
    f"Validation accuracy: {val_accuracy * 100:.2f}%"
)

print(
    f"Test accuracy: {test_accuracy * 100:.2f}%"
)

print("\nTEST CLASSIFICATION REPORT")
print("-" * 55)

print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# Save the new model separately
MODEL_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(MODEL_FILE, "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
print("Location:", MODEL_FILE.resolve())

print("\nDETECTED-FRAME TRAINING COMPLETED!")
