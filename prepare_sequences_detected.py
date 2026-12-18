
import pandas as pd
import numpy as np
from pathlib import Path

LANDMARK_FILE = Path("data/processed/landmarks_all.csv")
MANIFEST_FILE = Path("data/processed/isl500_split_manifest.csv")

# Save to a NEW file. Do not overwrite the original sequences.
OUTPUT_FILE = Path(
    "data/processed/signova_sequences_detected.npz"
)

SEQUENCE_LENGTH = 30

print("SIGNOVA - DETECTED-FRAME SEQUENCE PREPARATION")
print("=" * 55)

# Load extracted landmarks and approved video split
landmarks = pd.read_csv(LANDMARK_FILE)
manifest = pd.read_csv(MANIFEST_FILE)

# Identify landmark coordinate columns
coordinate_columns = []

for hand in ["left", "right"]:
    for axis in ["x", "y", "z"]:
        for i in range(21):
            column = f"{hand}_{axis}{i}"

            if column in landmarks.columns:
                coordinate_columns.append(column)

# Complete feature list
feature_columns = [
    "left_present",
    "right_present"
] + coordinate_columns

if len(coordinate_columns) != 126:
    raise ValueError(
        f"Expected 126 coordinate columns, "
        f"found {len(coordinate_columns)}"
    )

print("Features per frame:", len(feature_columns))
print("Required sequence length:", SEQUENCE_LENGTH)

# Keep only videos included in our existing experiment
selected_paths = set(manifest["video_path"])

landmarks = landmarks[
    landmarks["video_path"].isin(selected_paths)
].copy()

# Video labels and splits
video_info = manifest.set_index("video_path")[
    ["label", "split"]
].to_dict("index")

sequences = []
labels = []
splits = []
video_paths = []

total_detected_frames = 0
total_original_frames = 0
videos_without_detection = 0

# Process each video separately
for video_path, group in landmarks.groupby("video_path"):

    # Maintain original frame order
    group = group.sort_values("frame_index")

    features = group[feature_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    features = np.nan_to_num(features)

    # Identify frames where at least one hand is detected
    detected_mask = (
        (features[:, 0] > 0.5) |
        (features[:, 1] > 0.5)
    )

    detected_indices = np.flatnonzero(detected_mask)

    total_original_frames += len(features)
    total_detected_frames += len(detected_indices)

    # Prioritize detected frames
    if len(detected_indices) > 0:

        usable_indices = detected_indices

    else:
        # Fallback for videos with no detected hands
        usable_indices = np.arange(len(features))
        videos_without_detection += 1

    # Select 30 frames in chronological order
    selected_indices = np.linspace(
        0,
        len(usable_indices) - 1,
        SEQUENCE_LENGTH
    ).round().astype(int)

    frame_indices = usable_indices[selected_indices]

    sequence = features[frame_indices]

    info = video_info[video_path]

    sequences.append(sequence)
    labels.append(info["label"])
    splits.append(info["split"])
    video_paths.append(video_path)

# Convert to NumPy arrays
X = np.array(sequences, dtype=np.float32)
y = np.array(labels)
split_array = np.array(splits)
paths = np.array(video_paths)

# Save the new experiment separately
np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y,
    splits=split_array,
    video_paths=paths
)

print("\nSEQUENCE PREPARATION REPORT")
print("-" * 55)

print("Total video sequences:", len(X))
print("Sequence shape:", X.shape)
print("Labels shape:", y.shape)
print("Unique classes:", len(np.unique(y)))

print("\nFRAME DETECTION REPORT")
print("-" * 55)

print("Original frames:", total_original_frames)
print("Frames with detected hands:", total_detected_frames)

detection_rate = (
    total_detected_frames / total_original_frames * 100
    if total_original_frames > 0 else 0
)

print("Overall detection rate:", round(detection_rate, 2), "%")
print("Videos without detected hands:", videos_without_detection)

print("\nSPLIT COUNTS")
for split_name in ["train", "validation", "test"]:
    print(
        split_name,
        ":",
        int(np.sum(split_array == split_name))
    )

print("\nFeatures per frame:", X.shape[2])

print("\nSaved:", OUTPUT_FILE.resolve())
print("\nDETECTED-FRAME SEQUENCE PREPARATION COMPLETED!")
