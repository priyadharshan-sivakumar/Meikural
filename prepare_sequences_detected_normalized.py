
import numpy as np
from pathlib import Path

# Input and output files
INPUT_FILE = Path("data/processed/signova_sequences_detected.npz")
OUTPUT_FILE = Path("data/processed/signova_sequences_detected_normalized.npz")


def normalize_hand(hand_features):
    """
    Normalize one hand using:
    - Landmark 0: wrist reference
    - Landmark 9: scale reference

    Input contains 63 values:
    21 X coordinates + 21 Y coordinates + 21 Z coordinates.
    """

    coordinates = hand_features.reshape(3, 21).copy()

    # Wrist coordinates
    wrist = coordinates[:, 0].copy()

    # Make wrist the origin
    coordinates = coordinates - wrist[:, np.newaxis]

    # Distance between wrist and landmark 9
    scale = np.linalg.norm(coordinates[:, 9])

    # Avoid division by zero
    if scale > 1e-6:
        coordinates = coordinates / scale

    return coordinates.reshape(63)


def normalize_sequence(sequence):
    """
    Normalize left and right hands independently.
    Keep presence flags unchanged.
    """

    normalized = sequence.copy()

    for frame_index in range(sequence.shape[0]):

        # Left hand
        left_present = sequence[frame_index, 0]

        if left_present > 0.5:
            left_features = sequence[frame_index, 1:64]
            normalized[frame_index, 1:64] = normalize_hand(
                left_features
            )
        else:
            normalized[frame_index, 1:64] = 0

        # Right hand
        right_present = sequence[frame_index, 64]

        if right_present > 0.5:
            right_features = sequence[frame_index, 65:128]
            normalized[frame_index, 65:128] = normalize_hand(
                right_features
            )
        else:
            normalized[frame_index, 65:128] = 0

    return normalized


def main():

    print("SIGNOVA: Detected-frame normalization started.")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    # Load original sequences
    data = np.load(INPUT_FILE)

    X = data["X"]
    y = data["y"]
    splits = data["splits"]

    print("\nOriginal dataset shape:", X.shape)

    # Normalize every video sequence
    X_normalized = np.zeros_like(X, dtype=np.float32)

    for index in range(len(X)):
        X_normalized[index] = normalize_sequence(X[index])

        if (index + 1) % 50 == 0:
            print(f"Processed {index + 1}/{len(X)} videos")

    # Save the new dataset
    np.savez_compressed(
        OUTPUT_FILE,
        X=X_normalized,
        y=y,
        splits=splits,
        video_paths=data["video_paths"]
    )

    print("\nNormalization completed!")
    print("Original shape:", X.shape)
    print("Normalized shape:", X_normalized.shape)
    print("Total videos:", len(X_normalized))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
