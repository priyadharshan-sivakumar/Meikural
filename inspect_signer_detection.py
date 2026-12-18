
import pandas as pd

# Load extracted landmarks
data = pd.read_csv("data/processed/landmarks_all.csv")

# Load split manifest
manifest = pd.read_csv(
    "data/processed/isl500_split_manifest.csv"
)

# Get test video paths
test_videos = manifest[
    manifest["split"] == "test"
]["video_path"].tolist()

# Filter ISL500 test videos directly
test_data = data[
    (data["dataset"] == "ISL500") &
    (data["video_path"].isin(test_videos))
].copy()

print("Test videos found:", test_data["video_path"].nunique())

# Check whether either hand was detected
test_data["hand_detected"] = (
    (test_data["left_present"] > 0.5) |
    (test_data["right_present"] > 0.5)
)

# Calculate detection rate per video
video_stats = test_data.groupby(
    ["signer", "video_path", "label"]
).agg(
    total_frames=("hand_detected", "size"),
    detected_frames=("hand_detected", "sum")
).reset_index()

video_stats["detection_rate"] = (
    video_stats["detected_frames"] /
    video_stats["total_frames"] * 100
)

# Compare signers
print("\n========== DETECTION BY SIGNER ==========")

summary = video_stats.groupby("signer").agg(
    videos=("video_path", "count"),
    average_detection=("detection_rate", "mean"),
    median_detection=("detection_rate", "median"),
    minimum_detection=("detection_rate", "min")
)

print(summary.round(2).to_string())

# Inspect User014
print("\n========== USER014 LOWEST DETECTION ==========")

user014 = video_stats[
    video_stats["signer"] == "User014"
].sort_values("detection_rate")

print(
    user014[
        [
            "label",
            "detection_rate",
            "total_frames",
            "detected_frames"
        ]
    ].to_string(index=False)
)
