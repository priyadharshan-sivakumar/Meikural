import numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from signova_features import canonicalize_dominant_hand, engineer_features

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def main():
    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]
    X_canon = canonicalize_dominant_hand(X)

    print("=== 1. FATHER vs MOTHER GEOMETRY IN ISL500 ===")
    for label in ["father", "mother"]:
        sub = X_canon[y == label]
        mask = sub[:, :, 0] > 0.5

        # Dominant hand coordinates: x=2..22, y=23..43, z=44..64
        wrist_x = sub[:, :, 2][mask]
        wrist_y = sub[:, :, 23][mask]
        wrist_z = sub[:, :, 44][mask]
        index_y = sub[:, :, 23 + 8][mask]
        thumb_x = sub[:, :, 2 + 4][mask]

        # Per-clip vertical travel and speed
        y_ranges, speeds = [], []
        for seq in sub:
            m = seq[:, 0] > 0.5
            wy = seq[m, 23]
            wx = seq[m, 2]
            if len(wy) > 1:
                y_ranges.append(np.max(wy) - np.min(wy))
                speeds.append(np.mean(np.hypot(np.diff(wx), np.diff(wy))))

        print(f"\n[{label.upper()}] ({len(sub)} videos)")
        print(f"  Wrist Y   -> mean: {np.mean(wrist_y):.3f} | min (highest): {np.min(wrist_y):.3f} | max: {np.max(wrist_y):.3f}")
        print(f"  Wrist Z   -> mean: {np.mean(wrist_z):.4f}")
        print(f"  Finger vs Wrist (index_y - wrist_y): {np.mean(index_y - wrist_y):.3f} (negative = fingers pointing up)")
        print(f"  Thumb vs Wrist  (thumb_x - wrist_x): {np.mean(thumb_x - wrist_x):.3f}")
        print(f"  Vertical range per clip: {np.mean(y_ranges):.3f} | Avg speed: {np.mean(speeds):.4f}")

    # Train a binary ExtraTrees just on father vs mother to see what separates them
    fm_mask = np.isin(y, ["father", "mother"])
    X_fm = engineer_features(X_canon[fm_mask])
    y_fm = y[fm_mask]

    clf = ExtraTreesClassifier(n_estimators=300, random_state=42)
    clf.fit(X_fm, y_fm)
    top_idx = np.argsort(clf.feature_importances_)[::-1][:10]
    print("\n=== 2. TOP FEATURE INDICES SEPARATING FATHER vs MOTHER ===")
    for idx in top_idx:
        print(f"  Feature #{idx:4d} | importance: {clf.feature_importances_[idx]:.4f}")


if __name__ == "__main__":
    main()