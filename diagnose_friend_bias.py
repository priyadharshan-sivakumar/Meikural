import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score
from benchmark_experiments import engineer_features

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def canonicalize_dominant_hand(X):
    """
    Aligns sequences so the primary active hand is always in slot 1 (left)
    and the secondary hand is in slot 2 (right), mirroring X when swapping.
    Reduces sensitivity to MediaPipe Left/Right handedness flips.
    """
    X_canon = X.copy()
    for i in range(len(X_canon)):
        l_count = np.sum(X_canon[i, :, 0] > 0.5)
        r_count = np.sum(X_canon[i, :, 1] > 0.5)

        if r_count > l_count:
            l_pres = X_canon[i, :, 0].copy()
            r_pres = X_canon[i, :, 1].copy()
            l_coords = X_canon[i, :, 2:65].copy()
            r_coords = X_canon[i, :, 65:128].copy()

            # Mirror X coordinates (indices 0..20) where hand is present
            l_mask = l_pres > 0.5
            r_mask = r_pres > 0.5
            l_coords[l_mask, 0:21] = 1.0 - l_coords[l_mask, 0:21]
            r_coords[r_mask, 0:21] = 1.0 - r_coords[r_mask, 0:21]

            X_canon[i, :, 0] = r_pres
            X_canon[i, :, 1] = l_pres
            X_canon[i, :, 2:65] = r_coords
            X_canon[i, :, 65:128] = l_coords

    return X_canon


def main():
    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    X_te = X[te]
    y_te = y[te]

    # 1. Diagnose current ExtraTrees 'friend' predictions
    X_eng = engineer_features(X)
    clf = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_eng[tr], y[tr])
    preds = clf.predict(X_eng[te])

    friend_mask = preds == "friend"
    print("=== 1. ACTUAL LABELS PREDICTED AS 'friend' (23 test videos) ===")
    print(dict(Counter(y_te[friend_mask])))

    def stats_summary(name, X_sub):
        l_mean = np.mean(X_sub[:, :, 0] > 0.5) * 100
        r_mean = np.mean(X_sub[:, :, 1] > 0.5) * 100
        uniq = np.mean([len(np.unique(seq, axis=0)) for seq in X_sub])
        print(
            f"{name:<32} | Left: {l_mean:5.1f}% | Right: {r_mean:5.1f}% | "
            f"Avg unique frames/30: {uniq:4.1f}"
        )

    print("\n=== 2. HANDEDNESS & FRAME DENSITY COMPARISON ===")
    stats_summary("Train: 'friend' (10 videos)", X[tr & (y == "friend")])
    stats_summary("Train: all other classes", X[tr & (y != "friend")])
    stats_summary("Test: predicted as 'friend'", X_te[friend_mask])
    stats_summary("Test: all other predictions", X_te[~friend_mask])

    # 3. Test Dominant-Hand Canonicalization
    print("\n=== 3. DOMINANT-HAND CANONICALIZATION TEST ===")
    X_canon = canonicalize_dominant_hand(X)
    X_canon_eng = engineer_features(X_canon)

    clf_canon = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf_canon.fit(X_canon_eng[tr], y[tr])

    val_acc = accuracy_score(y[va], clf_canon.predict(X_canon_eng[va])) * 100
    test_preds = clf_canon.predict(X_canon_eng[te])
    test_acc = accuracy_score(y_te, test_preds) * 100
    macro_f1 = f1_score(y_te, test_preds, average="macro", zero_division=0) * 100
    top_cls, top_cnt = Counter(test_preds).most_common(1)[0]

    print(
        f"Canonical Norm+Vel + ExtraTrees  | Val: {val_acc:5.2f}% | Test: {test_acc:5.2f}% | "
        f"Macro-F1: {macro_f1:5.2f}% | Max bias: {top_cls} ({top_cnt}/81)"
    )


if __name__ == "__main__":
    main()