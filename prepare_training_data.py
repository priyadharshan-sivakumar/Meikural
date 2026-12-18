
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/landmarks_all.csv")
OUTPUT_DIR = Path("data/processed")

print("SIGNOVA - TRAINING DATA PREPARATION")
print("=" * 45)

df = pd.read_csv(INPUT_FILE)

# One record per original video
video_df = (
    df.groupby("video_path", as_index=False)
    .agg(
        label=("label", "first"),
        dataset=("dataset", "first"),
        signer=("signer", "first"),
        frames=("frame_index", "count"),
        detected_frames=(
            "left_present",
            "sum"
        )
    )
)

# Count both left and right hand detections
right_counts = (
    df.groupby("video_path")["right_present"].sum()
)

video_df["right_detected_frames"] = (
    video_df["video_path"].map(right_counts)
)

video_df["total_detected_frames"] = (
    video_df["detected_frames"]
    + video_df["right_detected_frames"]
)

# Select signs with at least 16 videos
class_counts = video_df.groupby("label")["video_path"].nunique()

selected_classes = class_counts[
    class_counts >= 16
].index.tolist()

training_videos = video_df[
    video_df["label"].isin(selected_classes)
].copy()

# Save video-level manifest
output_file = OUTPUT_DIR / "training_manifest.csv"

training_videos.to_csv(output_file, index=False)

print("\nTOTAL DATASET")
print("Videos:", len(video_df))
print("Classes:", video_df["label"].nunique())

print("\nSELECTED TRAINING DATA")
print("Selected classes:", len(selected_classes))
print("Selected videos:", len(training_videos))

print("\nVIDEOS PER SELECTED SIGN")
print(
    training_videos.groupby("label")["video_path"]
    .nunique()
    .sort_values()
    .to_string()
)

print("\nSIGNER DIVERSITY")
print(
    training_videos.groupby("label")["signer"]
    .nunique()
    .to_string()
)

print("\nSaved:", output_file.resolve())
print("\nTRAINING DATA PREPARATION COMPLETED!")
