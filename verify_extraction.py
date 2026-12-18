import pandas as pd
from pathlib import Path

FILE_PATH = Path("data/processed/landmarks_all.csv")

print("SIGNOVA - DATASET VERIFICATION")
print("=" * 45)

if not FILE_PATH.exists():
    print("ERROR: Output CSV not found!")
    raise SystemExit

df = pd.read_csv(FILE_PATH)

print("\n1. DATASET SIZE")
print("Total frame records:", len(df))
print("Total columns:", len(df.columns))
print("Unique videos:", df["video_path"].nunique())
print("Unique sign classes:", df["label"].nunique())

print("\n2. VIDEOS PER SIGN")
summary = df.groupby("label").agg(
    videos=("video_path", "nunique"),
    frames=("frame_index", "count")
)

print(summary.to_string())

print("\n3. HAND DETECTION")
print("Frames with left hand:",
      int(df["left_present"].sum()))

print("Frames with right hand:",
      int(df["right_present"].sum()))

print("Frames with at least one hand:",
      int(((df["left_present"] == 1) |
           (df["right_present"] == 1)).sum()))

print("\n4. DATA QUALITY")
print("Missing labels:", df["label"].isna().sum())
print("Missing video paths:", df["video_path"].isna().sum())

print("\nVERIFICATION COMPLETED!")