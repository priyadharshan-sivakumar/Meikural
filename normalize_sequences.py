
import numpy as np
from pathlib import Path

INPUT_FILE = Path("data/processed/signova_sequences.npz")
OUTPUT_FILE = Path("data/processed/signova_sequences_normalized.npz")

print("SIGNOVA - LANDMARK NORMALIZATION")
print("=" * 45)

data = np.load(INPUT_FILE)
X = data["X"].copy()


def get_hand_coordinates(frame, start):
    values = frame[start:start + 63]

    return np.stack([
        values[0:21],
        values[21:42],
        values[42:63]
    ], axis=1)


def store_hand_coordinates(frame, start, hand):
    frame[start:start + 63] = np.concatenate([
        hand[:, 0],
        hand[:, 1],
        hand[:, 2]
    ])


def normalize_frame(frame):

    left_present = frame[0] > 0.5
    right_present = frame[1] > 0.5

    if not left_present and not right_present:
        return frame

    left = get_hand_coordinates(frame, 2)
    right = get_hand_coordinates(frame, 65)

    # Choose a detected hand as reference
    reference = left if left_present else right

    wrist = reference[0]

    scale = np.linalg.norm(
        reference[9, :2] - wrist[:2]
    )

    if scale < 1e-6:
        return frame

    # Normalize only detected hands
    if left_present:
        left = (left - wrist) / scale
        store_hand_coordinates(frame, 2, left)

    if right_present:
        right = (right - wrist) / scale
        store_hand_coordinates(frame, 65, right)

    return frame


# Normalize every video frame
for video_index in range(len(X)):
    for frame_index in range(X.shape[1]):
        X[video_index, frame_index] = normalize_frame(
            X[video_index, frame_index]
        )

# Save normalized data
np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=data["y"],
    splits=data["splits"],
    video_paths=data["video_paths"]
)

print("\nNORMALIZATION REPORT")
print("Videos:", X.shape[0])
print("Frames per video:", X.shape[1])
print("Features per frame:", X.shape[2])

print("\nSaved:", OUTPUT_FILE.resolve())
print("\nNORMALIZATION COMPLETED!")
