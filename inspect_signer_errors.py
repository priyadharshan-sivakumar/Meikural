
import pandas as pd

# Load test prediction results
predictions = pd.read_csv(
    "data/processed/detected_model_test_predictions.csv"
)

# Load original split manifest
manifest = pd.read_csv(
    "data/processed/isl500_split_manifest.csv"
)

# Keep only test videos
manifest = manifest[manifest["split"] == "test"]

# Match predictions with signer information
results = predictions.merge(
    manifest[["video_path", "signer"]],
    on="video_path",
    how="left"
)

# Check predictions for each signer
print("\n========== SIGNER PERFORMANCE ==========")

for signer, group in results.groupby("signer"):

    accuracy = group["correct"].astype(bool).mean() * 100

    print(f"\nSigner: {signer}")
    print("Videos:", len(group))
    print("Correct:", group["correct"].astype(bool).sum())
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nPredicted labels:")
    print(group["predicted"].value_counts().to_string())

# Check which signer produces FRIEND predictions
print("\n========== FRIEND PREDICTIONS ==========")

friend_predictions = results[
    results["predicted"] == "friend"
]

print(
    friend_predictions[
        ["signer", "actual", "predicted", "correct"]
    ].to_string(index=False)
)
