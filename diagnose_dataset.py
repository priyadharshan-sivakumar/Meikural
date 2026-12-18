
import pandas as pd

# Load extracted landmark data and train/test manifest
DATA_FILE = "data/processed/landmarks_all.csv"
MANIFEST_FILE = "data/processed/isl500_split_manifest.csv"

print("SIGNOVA - DATASET DIAGNOSTICS")
print("=" * 55)

data = pd.read_csv(DATA_FILE)
manifest = pd.read_csv(MANIFEST_FILE)

# Keep only videos included in our ISL500 experiment
data = data[data["dataset"] == "ISL500"].copy()

# A frame is detected if at least one hand is present
data["hand_detected"] = (
    (data["left_present"] == 1) |
    (data["right_present"] == 1)
)

# Calculate detection statistics for every video
video_stats = (
    data.groupby("video_path")
    .agg(
        total_frames=("frame_index", "count"),
        detected_frames=("hand_detected", "sum")
    )
    .reset_index()
)

video_stats["detection_rate"] = (
    video_stats["detected_frames"] /
    video_stats["total_frames"] * 100
)

# Add labels and train/validation/test information
report = video_stats.merge(
    manifest[["video_path", "label", "split"]],
    on="video_path",
    how="inner"
)

print("\n1. OVERALL DETECTION QUALITY")
print("-" * 55)

print("Videos analysed:", len(report))
print("Average detection rate:",
      round(report["detection_rate"].mean(), 2), "%")

print("Videos with less than 25% detection:",
      (report["detection_rate"] < 25).sum())

print("\n2. DETECTION QUALITY BY DATA SPLIT")
print("-" * 55)

print(
    report.groupby("split")["detection_rate"]
    .agg(["count", "mean", "median"])
    .round(2)
)

print("\n3. DETECTION QUALITY BY SIGN")
print("-" * 55)

class_report = (
    report.groupby("label")["detection_rate"]
    .agg(["count", "mean", "median"])
    .sort_values("mean")
    .round(2)
)

print(class_report.to_string())

print("\n4. 10 VIDEOS WITH THE LOWEST DETECTION")
print("-" * 55)

print(
    report.sort_values("detection_rate")[
        ["label", "split", "detection_rate",
         "detected_frames", "total_frames"]
    ].head(10).to_string(index=False)
)

# Save the diagnostic report
report.to_csv(
    "data/processed/detection_quality_report.csv",
    index=False
)

print("\nDiagnostic report saved successfully!")
print("File: data/processed/detection_quality_report.csv")
