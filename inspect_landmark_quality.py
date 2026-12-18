
import pandas as pd
import numpy as np

data = pd.read_csv("data/processed/landmarks_all.csv")

manifest = pd.read_csv(
    "data/processed/isl500_split_manifest.csv"
)

test_paths = manifest[
    manifest["split"] == "test"
]["video_path"].tolist()

test_data = data[
    (data["dataset"] == "ISL500") &
    (data["video_path"].isin(test_paths))
].copy()

# Calculate whether hands are detected
test_data["left_detected"] = test_data["left_present"] > 0.5
test_data["right_detected"] = test_data["right_present"] > 0.5

test_data["hand_type"] = np.select(
    [
        test_data["left_detected"] & test_data["right_detected"],
        test_data["left_detected"],
        test_data["right_detected"]
    ],
    ["Both", "Left only", "Right only"],
    default="None"
)

# Calculate approximate hand bounding-box size
for hand in ["left", "right"]:

    x_columns = [f"{hand}_x{i}" for i in range(21)]
    y_columns = [f"{hand}_y{i}" for i in range(21)]

    test_data[f"{hand}_width"] = (
        test_data[x_columns].max(axis=1) -
        test_data[x_columns].min(axis=1)
    )

    test_data[f"{hand}_height"] = (
        test_data[y_columns].max(axis=1) -
        test_data[y_columns].min(axis=1)
    )

print("\n========== HAND DETECTION TYPE ==========")

print(
    pd.crosstab(
        test_data["signer"],
        test_data["hand_type"],
        normalize="index"
    ).mul(100).round(2).to_string()
)

print("\n========== LANDMARK CHARACTERISTICS ==========")

for signer, group in test_data.groupby("signer"):

    print(f"\n{signer}")

    for hand in ["left", "right"]:

        detected = group[group[f"{hand}_present"] > 0.5]

        if len(detected) == 0:
            print(f"{hand}: No detections")
            continue

        print(
            f"{hand}: "
            f"width={detected[f'{hand}_width'].mean():.4f}, "
            f"height={detected[f'{hand}_height'].mean():.4f}"
        )

        print(
            f"  Wrist position: "
            f"x={detected[f'{hand}_x0'].mean():.4f}, "
            f"y={detected[f'{hand}_y0'].mean():.4f}"
        )
