
from huggingface_hub import snapshot_download
from pathlib import Path

# Dataset details
REPO_ID = "vidit031/isl-isolated-40words"
SAVE_DIR = Path("data/raw/isl_isolated_40words")

# Create destination folder
SAVE_DIR.mkdir(parents=True, exist_ok=True)

print("SIGNOVA dataset download started...")
print("Downloading only metadata and video files.")

snapshot_download(
    repo_id=REPO_ID,
    repo_type="dataset",
    local_dir=str(SAVE_DIR),
    allow_patterns=[
        "README.md",
        "metadata.csv",
        "**/*.mp4",
        "**/sources.txt"
    ],
    max_workers=4
)

print("\nDownload completed!")
print("Dataset location:", SAVE_DIR.resolve())
