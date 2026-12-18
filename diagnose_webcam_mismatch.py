import numpy as np
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from signova_features import canonicalize_dominant_hand

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def engineer_features_centered(X):
    """
    Centers wrist X and Z coordinates around the sign's own mean position so
    sitting left/right or closer/farther on a webcam does not shift predictions,
    while keeping vertical Y height to separate forehead vs. chin signs.
    """
    N, T, _ = X.shape
    left_present = X[:, :, 0:1]
    right_present = X[:, :, 1:2]

    left_raw = X[:, :, 2:65].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)
    right_raw = X[:, :, 65:128].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)

    def normalize_hand(hand, present):
        mask = present > 0.5
        wrist = hand[:, :, 0:1, :]
        palm_vec = hand[:, :, 9:10, :] - wrist
        scale = np.linalg.norm(palm_vec, axis=-1, keepdims=True)
        scale = np.where(scale < 1e-4, 1.0, scale)

        rel_shape = ((hand - wrist) / scale) * mask[:, :, :, None]
        shape_flat = rel_shape[:, :, 1:, :].reshape(N, T, 60)

        wrist_pos = hand[:, :, 0, :] * mask
        count = np.maximum(np.sum(mask, axis=1, keepdims=True), 1.0)
        mean_pos = np.sum(wrist_pos, axis=1, keepdims=True) / count
        rel_traj = (wrist_pos - mean_pos) * mask
        abs_y = wrist_pos[:, :, 1:2]

        # [dx, dy, dz relative to sign center + vertical Y height] -> 4 features
        wrist_feats = np.concatenate([rel_traj, abs_y], axis=-1)
        return shape_flat, wrist_feats, wrist_pos

    l_shape, l_wrist_f, l_raw_w = normalize_hand(left_raw, left_present)
    r_shape, r_wrist_f, r_raw_w = normalize_hand(right_raw, right_present)

    both_present = (left_present > 0.5) & (right_present > 0.5)
    inter_hand = (r_raw_w - l_raw_w) * both_present

    frame_feats = np.concatenate(
        [left_present, right_present, l_shape, r_shape, l_wrist_f, r_wrist_f, inter_hand],
        axis=-1,
    )

    velocity = np.diff(frame_feats, axis=1, prepend=frame_feats[:, :1, :])

    mean_f = np.mean(frame_feats, axis=1)
    std_f = np.std(frame_feats, axis=1)
    delta_f = frame_feats[:, -1, :] - frame_feats[:, 0, :]
    vel_mean = np.mean(np.abs(velocity), axis=1)

    idx_15 = np.linspace(0, T - 1, 15).round().astype(int)
    seq_flat = np.concatenate(
        [frame_feats[:, idx_15, :], velocity[:, idx_15, :]], axis=-1
    ).reshape(N, -1)

    combined = np.concatenate([seq_flat, mean_f, std_f, delta_f, vel_mean], axis=-1)
    return np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)


def main():
    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]

    X_canon = canonicalize_dominant_hand(X)

    print("=== 1. DATASET GEOMETRY FOR KINSHIP/PRONOUN SIGNS ===")
    for label in ["father", "mother", "she", "sister"]:
        sub = X_canon[y == label]
        mask = sub[:, :, 0] > 0.5
        wx = sub[:, :, 2][mask]
        wy = sub[:, :, 23][mask]
        two_hand = np.mean(sub[:, :, 1] > 0.5) * 100
        print(
            f"{label:<8} | Mean X: {np.mean(wx):.3f} | Mean Y: {np.mean(wy):.3f} | "
            f"Topmost Y (min): {np.min(wy):.3f} | 2nd-hand active: {two_hand:4.1f}%"
        )

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    X_feat = engineer_features_centered(X_canon)

    clf = ExtraTreesClassifier(
        n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
    )
    clf.fit(X_feat[tr], y[tr])

    val_preds = clf.predict(X_feat[va])
    test_preds = clf.predict(X_feat[te])

    print("\n=== 2. HORIZONTAL-CENTERED MODEL BENCHMARK ===")
    print(f"Validation Accuracy: {accuracy_score(y[va], val_preds) * 100:.2f}%")
    print(f"Test Accuracy:       {accuracy_score(y[te], test_preds) * 100:.2f}%")
    print(f"Macro-F1:            {f1_score(y[te], test_preds, average='macro', zero_division=0) * 100:.2f}%")

    print("\n=== 3. TARGET CLASSES ON TEST SET ===")
    report = classification_report(y[te], test_preds, output_dict=True, zero_division=0)
    for cls in ["father", "mother", "she", "sister"]:
        m = report[cls]
        print(f"{cls:<8} | Precision: {m['precision']:.2f} | Recall: {m['recall']:.2f} | F1: {m['f1-score']:.2f}")


if __name__ == "__main__":
    main()