
import pandas as pd

FILE = "data/processed/training_manifest.csv"

df = pd.read_csv(FILE)

print("SIGNOVA - SOURCE-WISE DATA INSPECTION")
print("=" * 55)

# Number of videos for each sign in each dataset
source_table = pd.crosstab(
    df["label"],
    df["dataset"],
    values=df["video_path"],
    aggfunc="nunique"
).fillna(0).astype(int)

print("\n1. VIDEOS PER SIGN PER DATASET")
print(source_table.to_string())

# Inspect ISL500 signer distribution
isl500 = df[df["dataset"] == "ISL500"]

print("\n2. ISL500 VIDEOS PER SIGNER")
print(
    isl500.groupby("signer")["video_path"]
    .nunique()
    .to_string()
)

print("\n3. ISL500 SIGNER COUNT PER SIGN")
print(
    isl500.groupby("label")["signer"]
    .nunique()
    .to_string()
)

print("\n4. SAMPLE RECORDS")
print(
    df[["label", "dataset", "signer", "video_path"]]
    .head(12)
    .to_string(index=False)
)

print("\nINSPECTION COMPLETED!")
