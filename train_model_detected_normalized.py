
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# File paths
DATA_FILE = Path(
    "data/processed/signova_sequences_detected_normalized.npz"
)

MODEL_FILE = Path(
    "models/signova_svm_detected_normalized.pkl"
)


def main():

    print("SIGNOVA normalized model training started.")

    # Load dataset
    data = np.load(DATA_FILE)

    X = data["X"]
    y = data["y"]
    splits = data["splits"]

    # Flatten sequences for SVM
    X = X.reshape(X.shape[0], -1)

    # Separate datasets
    X_train = X[splits == "train"]
    y_train = y[splits == "train"]

    X_val = X[splits == "validation"]
    y_val = y[splits == "validation"]

    X_test = X[splits == "test"]
    y_test = y[splits == "test"]

    print("\nDataset information:")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))
    print("Number of classes:", len(np.unique(y)))

    # Build model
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
    print("\nTraining model...")
    model.fit(X_train, y_train)

    # Validation
    val_predictions = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, val_predictions)

    print("\nValidation accuracy:",
          round(val_accuracy * 100, 2), "%")

    # Final test evaluation
    test_predictions = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print("\nTest accuracy:",
          round(test_accuracy * 100, 2), "%")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    # Save model
    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully!")
    print("Model location:", MODEL_FILE)

    print("\nPrevious best test accuracy: 44.44%")
    print("New normalized test accuracy:",
          round(test_accuracy * 100, 2), "%")


if __name__ == "__main__":
    main()
