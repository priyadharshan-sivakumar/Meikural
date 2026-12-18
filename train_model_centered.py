import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from signova_features import transform_sequences

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")
MODEL_FILE = Path("models/signova_et_centered.pkl")


def main():
    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]

    X_feat = transform_sequences(X)
    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    clf = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_feat[tr], y[tr])

    print(f"Validation Accuracy: {accuracy_score(y[va], clf.predict(X_feat[va])) * 100:.2f}%")
    print(f"Test Accuracy:       {accuracy_score(y[te], clf.predict(X_feat[te])) * 100:.2f}%")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "sequence_length": 30,
            "feature_version": "canonical_centered_v3",
            "classes": clf.classes_,
        },
        MODEL_FILE,
    )
    print("Saved:", MODEL_FILE.resolve())


if __name__ == "__main__":
    main()