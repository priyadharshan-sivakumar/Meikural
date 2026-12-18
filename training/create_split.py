
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/training_manifest.csv")
OUTPUT_FILE = Path("data/processed/isl500_split_manifest.csv")

print("SIGNOVA - SIGNER-INDEPENDENT DATA SPLIT")
print("=" * 50)

df = pd.read_csv(INPUT_FILE)

# Use ISL500 for the first controlled experiment
df = df[df["dataset"] == "ISL500"].copy()

# Assign complete signers to separate groups
train_signers = [f"User{i:03d}" for i in range(1, 11)]
val_signers = ["User011", "User012"]
test_signers = ["User013", "User014", "User015"]

def assign_split(signer):
    if signer in train_signers:
        return "train"
    elif signer in val_signers:
        return "validation"
    elif signer in test_signers:
        return "test"
    return "exclude"

df["split"] = df["signer"].apply(assign_split)

# Keep only the selected signers
df = df[df["split"] != "exclude"].copy()

# Verify that every class has all 15 videos
class_counts = df.groupby(["label", "split"]).size().unstack(fill_value=0)

print("\nVIDEOS PER SPLIT")
print(df["split"].value_counts().to_string())

print("\nCLASSES PER SPLIT")
print(class_counts.to_string())

print("\nTOTAL CLASSES:", df["label"].nunique())
print("TOTAL VIDEOS:", df["video_path"].nunique())

# Verify no signer overlaps
train = set(df[df["split"] == "train"]["signer"])
val = set(df[df["split"] == "validation"]["signer"])
test = set(df[df["split"] == "test"]["signer"])

assert train.isdisjoint(val)
assert train.isdisjoint(test)
assert val.isdisjoint(test)

assert (class_counts["train"] == 10).all()
assert (class_counts["validation"] == 2).all()
assert (class_counts["test"] == 3).all()

df.to_csv(OUTPUT_FILE, index=False)

print("\nSIGNER OVERLAP CHECK: PASSED")
print("CLASS DISTRIBUTION CHECK: PASSED")
print("Saved:", OUTPUT_FILE.resolve())
print("\nSPLIT CREATED SUCCESSFULLY!")
