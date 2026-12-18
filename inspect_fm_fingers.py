import numpy as np
import pandas as pd
from pathlib import Path
from signova_features import canonicalize_dominant_hand

DATA_FILE = Path("data/processed/signova_sequences_detected.npz")
MANIFEST_FILE = Path("data/processed/isl500_split_manifest.csv")


def main():
    data = np.load(DATA_FILE)
    X, y = data["X"], data["y"]
    X_canon = canonicalize_dominant_hand(X)

    print("=== ISL500 FINGER POSTURE COMPARISON (FRAMES 3–10) ===\n")
    for label in ["father", "mother"]:
        sub = X_canon[y == label][:, 3:11, :]  # First third of the sign
        N, T, _ = sub.shape
        mask = sub[:, :, 0] > 0.5

        hand = sub[:, :, 2:65].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)
        wrist = hand[:, :, 0:1, :]
        scale = np.linalg.norm(hand[:, :, 9:10, :] - wrist, axis=-1, keepdims=True)
        scale = np.where(scale < 1e-4, 1.0, scale)
        rel = (hand - wrist) / scale

        # Normalized distances (higher = more extended/apart, lower = curled/pinched)
        tip_ext = np.linalg.norm(rel[:, :, [4, 8, 12, 16, 20], :], axis=-1)[mask]
        index_thumb_pinch = np.linalg.norm(rel[:, :, 8, :] - rel[:, :, 4, :], axis=-1)[mask]
        index_middle_spread = np.linalg.norm(rel[:, :, 8, :] - rel[:, :, 12, :], axis=-1)[mask]

        print(f"[{label.upper()}]")
        print(f"  Fingertip extensions (Thumb, Index, Middle, Ring, Pinky): {np.round(tip_ext.mean(axis=0), 2)}")
        print(f"  Index-to-Thumb pinch distance:  {index_thumb_pinch.mean():.2f}")
        print(f"  Index-to-Middle finger spread:  {index_middle_spread.mean():.2f}\n")

    if MANIFEST_FILE.exists():
        df = pd.read_csv(MANIFEST_FILE)
        print("=== REFERENCE VIDEOS IN YOUR PROJECT FOLDER ===")
        for label in ["father", "mother"]:
            sample = df[df["label"] == label]["video_path"].iloc[0]
            print(f"  {label:<6}: {sample}")


if __name__ == "__main__":
    main()