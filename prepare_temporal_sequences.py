
import numpy as np
from pathlib import Path

INPUT_FILE = Path(
    "data/processed/signova_sequences.npz"
)

OUTPUT_FILE = Path(
    "data/processed/signova_sequences_temporal.npz"
)

print("SIGNOVA - TEMPORAL FEATURE PREPARATION")
print("=" * 50)

# Load original sequences
data = np.load(INPUT_FILE)

X = data["X"].astype(np.float32)

print("Original shape:", X.shape)

# Extract hand coordinates only.
# Frame layout:
# 0: left_present
# 1: right_present
# 2:65: left hand coordinates
# 65:128: right hand coordinates

coordinates = np.concatenate(
    [X[:, :, 2:65], X[:, :, 65:128]],
    axis=2
)

print("Coordinate shape:", coordinates.shape)

# Calculate movement between consecutive frames
movement = np.diff(
    coordinates,
    axis=1,
    prepend=coordinates[:, 0:1, :]
)

print("Movement shape:", movement.shape)

# Combine original features and movement features
X_temporal = np.concatenate(
    [X, movement],
    axis=2
)

print("Temporal dataset shape:", X_temporal.shape)

# Save new dataset
np.savez_compressed(
    OUTPUT_FILE,
    X=X_temporal,
    y=data["y"],
    splits=data["splits"],
    video_paths=data["video_paths"]
)

print("\nTEMPORAL DATASET REPORT")
print("Videos:", X_temporal.shape[0])
print("Frames per video:", X_temporal.shape[1])
print("Features per frame:", X_temporal.shape[2])
print("Number of classes:", len(np.unique(data["y"])))

print("\nSaved:", OUTPUT_FILE.resolve())
print("\nTEMPORAL FEATURE PREPARATION COMPLETED!")
