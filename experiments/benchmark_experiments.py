import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from collections import Counter

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")


def engineer_features(X):
    """
    Input X shape: (N, 30, 128)
      col 0: left_present
      col 1: right_present
      col 2:65: left_x0..20, left_y0..20, left_z0..20
      col 65:128: right_x0..20, right_y0..20, right_z0..20
    """
    N, T, _ = X.shape
    left_present = X[:, :, 0:1]
    right_present = X[:, :, 1:2]

    # Reshape (N, T, 63) -> (N, T, 3, 21) -> (N, T, 21, 3)
    left_raw = X[:, :, 2:65].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)
    right_raw = X[:, :, 65:128].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)

    def normalize_hand(hand, present):
        wrist = hand[:, :, 0:1, :]
        # Scale by distance from wrist (0) to middle MCP (9)
        palm_vec = hand[:, :, 9:10, :] - wrist
        scale = np.linalg.norm(palm_vec, axis=-1, keepdims=True)
        scale = np.where(scale < 1e-4, 1.0, scale)

        rel_shape = ((hand - wrist) / scale) * present[:, :, :, None]
        # Keep non-wrist landmarks (20 * 3 = 60) + normalized wrist trajectory (3)
        shape_flat = rel_shape[:, :, 1:, :].reshape(N, T, 60)
        wrist_pos = hand[:, :, 0, :] * present
        return shape_flat, wrist_pos

    l_shape, l_wrist = normalize_hand(left_raw, left_present)
    r_shape, r_wrist = normalize_hand(right_raw, right_present)

    # Inter-hand relative vector when both hands are visible
    both_present = (left_present > 0.5) & (right_present > 0.5)
    inter_hand = (r_wrist - l_wrist) * both_present

    # Combine per-frame spatial features: (N, T, 131)
    frame_feats = np.concatenate(
        [left_present, right_present, l_shape, r_shape, l_wrist, r_wrist, inter_hand],
        axis=-1,
    )

    # Frame-to-frame velocity (motion dynamics)
    velocity = np.diff(frame_feats, axis=1, prepend=frame_feats[:, :1, :])

    # Temporal summary statistics across the 30 frames (captures overall trajectory)
    mean_f = np.mean(frame_feats, axis=1)
    std_f = np.std(frame_feats, axis=1)
    delta_f = frame_feats[:, -1, :] - frame_feats[:, 0, :]
    vel_mean = np.mean(np.abs(velocity), axis=1)

    # Downsample sequence to 15 evenly spaced frames to avoid overfitting
    idx_15 = np.linspace(0, T - 1, 15).round().astype(int)
    seq_flat = np.concatenate([frame_feats[:, idx_15, :], velocity[:, idx_15, :]], axis=-1).reshape(N, -1)

    # Full engineered representation
    combined = np.concatenate([seq_flat, mean_f, std_f, delta_f, vel_mean], axis=-1)
    return np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)


def evaluate(name, model, X_tr, y_tr, X_va, y_va, X_te, y_te):
    model.fit(X_tr, y_tr)
    val_acc = accuracy_score(y_va, model.predict(X_va)) * 100
    test_pred = model.predict(X_te)
    test_acc = accuracy_score(y_te, test_pred) * 100
    macro_f1 = f1_score(y_te, test_pred, average="macro", zero_division=0) * 100
    top_class, top_count = Counter(test_pred).most_common(1)[0]
    print(
        f"{name:<34} | Val: {val_acc:5.2f}% | Test: {test_acc:5.2f}% | "
        f"Macro-F1: {macro_f1:5.2f}% | Max bias: {top_class} ({top_count}/81)"
    )


def main():
    if not DATA_FILE.exists():
        print(f"ERROR: Could not find {DATA_FILE}")
        return

    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]

    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"

    print("SIGNOVA - ISOLATED FEATURE & MODEL BENCHMARK")
    print("=" * 95)

    # 1. Baseline reproduction
    X_raw_tr = X[tr].reshape(np.sum(tr), -1)
    X_raw_va = X[va].reshape(np.sum(va), -1)
    X_raw_te = X[te].reshape(np.sum(te), -1)

    baseline_svm = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
    ])
    evaluate("0. Baseline Raw + RBF SVM", baseline_svm, X_raw_tr, y[tr], X_raw_va, y[va], X_raw_te, y[te])

    # 2. Engineered features
    X_eng = engineer_features(X)
    X_eng_tr, X_eng_va, X_eng_te = X_eng[tr], X_eng[va], X_eng[te]
    print(f"\nEngineered feature vector size: {X_eng.shape[1]} features/video\n")

    models = [
        ("1. Norm+Vel + RBF SVM (C=3)", Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced")),
        ])),
        ("2. Norm+Vel + Linear SVM", Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", C=0.05, class_weight="balanced")),
        ])),
        ("3. Norm+Vel + LogisticReg (L2)", Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced")),
        ])),
        ("4. Norm+Vel + MLP Neural Net", Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1.0, max_iter=500, early_stopping=True, random_state=42)),
        ])),
        ("5. Norm+Vel + ExtraTrees", ExtraTreesClassifier(
            n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ]

    for name, clf in models:
        evaluate(name, clf, X_eng_tr, y[tr], X_eng_va, y[va], X_eng_te, y[te])


if __name__ == "__main__":
    main()