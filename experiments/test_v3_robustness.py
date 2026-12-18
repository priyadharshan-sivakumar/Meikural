import numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from signova_features import canonicalize_dominant_hand

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def engineer_features_v3(X):
    """
    Adds shift-invariant peak (min/max/range) trajectory features on top of
    wrist-centered normalization and velocity so live rolling buffers match
    trimmed training clips more reliably.
    """
    N, T, _ = X.shape
    left_present = X[:, :, 0:1]
    right_present = X[:, :, 1:2]

    left_raw = X[:, :, 2:65].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)
    right_raw = X[:, :, 65:128].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)

    def normalize_hand(hand, present):
        wrist = hand[:, :, 0:1, :]
        palm_vec = hand[:, :, 9:10, :] - wrist
        scale = np.linalg.norm(palm_vec, axis=-1, keepdims=True)
        scale = np.where(scale < 1e-4, 1.0, scale)

        rel_shape = ((hand - wrist) / scale) * present[:, :, :, None]
        shape_flat = rel_shape[:, :, 1:, :].reshape(N, T, 60)
        wrist_pos = hand[:, :, 0, :] * present
        return shape_flat, wrist_pos

    l_shape, l_wrist = normalize_hand(left_raw, left_present)
    r_shape, r_wrist = normalize_hand(right_raw, right_present)

    both_present = (left_present > 0.5) & (right_present > 0.5)
    inter_hand = (r_wrist - l_wrist) * both_present

    frame_feats = np.concatenate(
        [left_present, right_present, l_shape, r_shape, l_wrist, r_wrist, inter_hand],
        axis=-1,
    )

    velocity = np.diff(frame_feats, axis=1, prepend=frame_feats[:, :1, :])

    # Shift-invariant summary & peak trajectory statistics
    mean_f = np.mean(frame_feats, axis=1)
    std_f = np.std(frame_feats, axis=1)
    min_f = np.min(frame_feats, axis=1)
    max_f = np.max(frame_feats, axis=1)
    range_f = max_f - min_f
    delta_f = frame_feats[:, -1, :] - frame_feats[:, 0, :]
    vel_mean = np.mean(np.abs(velocity), axis=1)

    idx_15 = np.linspace(0, T - 1, 15).round().astype(int)
    seq_flat = np.concatenate(
        [frame_feats[:, idx_15, :], velocity[:, idx_15, :]], axis=-1
    ).reshape(N, -1)

    combined = np.concatenate(
        [seq_flat, mean_f, std_f, min_f, max_f, range_f, delta_f, vel_mean], axis=-1
    )
    return np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]

    X_canon = canonicalize_dominant_hand(X)

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    X_tr_raw, y_tr = X_canon[tr], y[tr]
    X_va = engineer_features_v3(X_canon[va])
    X_te = engineer_features_v3(X_canon[te])

    # Create shifted sub-windows on training clips to mimic live rolling buffers
    idx_early = np.linspace(0, 25, 30).round().astype(int)
    idx_late = np.linspace(4, 29, 30).round().astype(int)

    X_tr_aug = np.concatenate(
        [X_tr_raw, X_tr_raw[:, idx_early, :], X_tr_raw[:, idx_late, :]], axis=0
    )
    y_tr_aug = np.concatenate([y_tr, y_tr, y_tr], axis=0)

    X_tr_feat = engineer_features_v3(X_tr_aug)

    clf = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_tr_feat, y_tr_aug)

    val_preds = clf.predict(X_va)
    test_preds = clf.predict(X_te)

    print(f"V3 Validation Accuracy: {accuracy_score(y[va], val_preds) * 100:.2f}%")
    print(f"V3 Test Accuracy:       {accuracy_score(y[te], test_preds) * 100:.2f}%")
    print(f"V3 Macro-F1:            {f1_score(y[te], test_preds, average='macro', zero_division=0) * 100:.2f}%")

    # Specifically inspect father, mother, she, sister on the test set
    target_classes = ["father", "mother", "she", "sister"]
    print("\n=== TARGET KINSHIP/PRONOUN CLASSES (TEST SET) ===")
    report = classification_report(y[te], test_preds, output_dict=True, zero_division=0)
    for cls in target_classes:
        m = report[cls]
        print(f"{cls:<8} | Precision: {m['precision']:.2f} | Recall: {m['recall']:.2f} | F1: {m['f1-score']:.2f}")


if __name__ == "__main__":
    main()