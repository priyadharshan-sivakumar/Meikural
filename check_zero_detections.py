import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report
from benchmark_experiments import engineer_features

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def main():
    data = np.load(DATA_FILE)
    X, y, splits, paths = data["X"], data["y"], data["splits"], data["video_paths"]

    # Check if a sequence has any detected hand frames at all
    has_hands = np.any((X[:, :, 0] > 0.5) | (X[:, :, 1] > 0.5), axis=1)

    for split_name in ["train", "validation", "test"]:
        mask = splits == split_name
        total = int(np.sum(mask))
        undetected = int(np.sum(mask & ~has_hands))
        print(f"{split_name:<10} | Total: {total:3d} | Zero-hand videos: {undetected:2d}")
        if undetected > 0:
            zero_labels = Counter(y[mask & ~has_hands])
            print(f"           -> Zero-hand classes: {dict(zero_labels)}")

    # Train ExtraTrees and check accuracy with vs without zero-hand videos
    X_eng = engineer_features(X)
    tr = splits == "train"
    te = splits == "test"

    clf = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_eng[tr], y[tr])
    preds = clf.predict(X_eng[te])

    print("\n=== TEST SET BREAKDOWN ===")
    print(f"All 81 test videos accuracy:      {accuracy_score(y[te], preds) * 100:.2f}%")

    te_detected = te & has_hands
    preds_det = clf.predict(X_eng[te_detected])
    print(
        f"Detected-only ({np.sum(te_detected)}/81) accuracy: "
        f"{accuracy_score(y[te_detected], preds_det) * 100:.2f}%"
    )

    print("\nTop predicted classes on detected-only test videos:")
    print(Counter(preds_det).most_common(10))


if __name__ == "__main__":
    main()