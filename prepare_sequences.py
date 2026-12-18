
import pandas as pd
import numpy as np
from pathlib import Path

LANDMARK_FILE = Path("data/processed/landmarks_all.csv")
MANIFEST_FILE = Path("data/processed/isl500_split_manifest.csv")
OUTPUT_FILE = Path("data/processed/signova_sequences.npz")

SEQUENCE_LENGTH = 30

print("SIGNOVA - SEQUENCE PREPARATION")
print("=" * 50)

# Load data
landmarks = pd.read_csv(LANDMARK_FILE)
manifest = pd.read_csv(MANIFEST_FILE)

# Identify the landmark coordinate columns
coordinate_columns = []

for hand in ["left", "right"]:
    for axis in ["x", "y", "z"]:
        for i in range(21):
            column = f"{hand}_{axis}{i}"
            if column in landmarks.columns:
                coordinate_columns.append(column)

# Add hand-presence information
feature_columns = [
    "left_present",
    "right_present"
] + coordinate_columns

print("Features per frame:", len(feature_columns))
print("Sequence length:", SEQUENCE_LENGTH)

if len(coordinate_columns) != 126:
    raise ValueError(
        f"Expected 126 coordinate columns, found {len(coordinate_columns)}"
    )

# Keep only videos in our approved split
selected_paths = set(manifest["video_path"])

landmarks = landmarks[
    landmarks["video_path"].isin(selected_paths)
].copy()

# Map each video to its label and split
video_info = manifest.set_index("video_path")[
    ["label", "split"]
].to_dict("index")

sequences = []
labels = []
splits = []
video_paths = []

# Process one video at a time
for video_path, group in landmarks.groupby("video_path"):

    group = group.sort_values("frame_index")

    # Get frame features
    features = group[feature_columns].fillna(0).to_numpy(
        dtype=np.float32
    )

    # Replace invalid numerical values
    features = np.nan_to_num(features)

    # Select 30 evenly spaced frames
    frame_indices = np.linspace(
        0,
        len(features) - 1,
        SEQUENCE_LENGTH
    ).round().astype(int)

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

# Save everything
np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    y=y,
    splits=split_array,
    video_paths=paths
)

print("\nSEQUENCE PREPARATION REPORT")
print("Total video sequences:", len(X))
print("Sequence shape:", X.shape)
print("Labels shape:", y.shape)

print("\nSPLIT COUNTS")
for split_name in ["train", "validation", "test"]:
    print(
        split_name,
        ":",
        int(np.sum(split_array == split_name))
    )

print("\nUnique classes:", len(np.unique(y)))
print("Features per frame:", X.shape[2])

print("\nSaved:", OUTPUT_FILE.resolve())
print("\nSEQUENCE PREPARATION COMPLETED!")
