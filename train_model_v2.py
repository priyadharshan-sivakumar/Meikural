import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report
from signova_features import transform_sequences

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "signova_et_v2.pkl"
REPORT_FILE = Path("data/processed/v2_model_test_predictions.csv")


def main():
    print("SIGNOVA - V2 CANONICAL EXTRATREES TRAINING")
    print("=" * 55)

    data = np.load(DATA_FILE)
    X, y, splits, paths = data["X"], data["y"], data["splits"], data["video_paths"]

    X_feat = transform_sequences(X)

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    clf = ExtraTreesClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("Training ExtraTrees classifier...")
    clf.fit(X_feat[tr], y[tr])

    val_preds = clf.predict(X_feat[va])
    test_preds = clf.predict(X_feat[te])

    val_acc = accuracy_score(y[va], val_preds) * 100
    test_acc = accuracy_score(y[te], test_preds) * 100

    print(f"\nValidation Accuracy: {val_acc:.2f}% ({np.sum(val_preds == y[va])}/{np.sum(va)})")
    print(f"Final Test Accuracy: {test_acc:.2f}% ({np.sum(test_preds == y[te])}/{np.sum(te)})\n")

    print("=== TEST CLASSIFICATION REPORT ===")
    print(classification_report(y[te], test_preds, zero_division=0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": clf,
        "sequence_length": 30,
        "feature_version": "canonical_norm_vel_v2",
        "classes": clf.classes_,
    }
    joblib.dump(artifact, MODEL_FILE)
    print("Saved v2 model to:", MODEL_FILE.resolve())

    pd.DataFrame({
        "video_path": paths[te],
        "actual": y[te],
        "predicted": test_preds,
        "correct": y[te] == test_preds,
    }).to_csv(REPORT_FILE, index=False)
    print("Saved test predictions to:", REPORT_FILE.resolve())


if __name__ == "__main__":
    main()