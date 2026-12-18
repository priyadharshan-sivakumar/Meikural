
import csv
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("data/raw/isl_isolated_40words")
CSV_FILE = DATASET_DIR / "metadata.csv"

if not CSV_FILE.exists():
    print("ERROR: metadata.csv not found!")
    raise SystemExit

word_counts = Counter()
review_counts = Counter()
source_counts = Counter()
license_counts = Counter()
missing_videos = []

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    print("Available columns:")
    print(reader.fieldnames)

    rows = list(reader)

    for row in rows:
        word = row.get("word", "").strip()
        review = row.get("review_status", "").strip()
        source = row.get("dataset", "").strip()
        license_name = row.get("license", "").strip()
        video_path = row.get("video_path", "").strip()

        word_counts[word] += 1
        review_counts[review] += 1
        source_counts[source] += 1
        license_counts[license_name] += 1

        if video_path:
            video_file = DATASET_DIR / Path(video_path.replace("/", "\\"))
            if not video_file.is_file():
                missing_videos.append(video_path)

print("\n========== SIGNOVA DATASET REPORT ==========")

print("\nTotal video records:", len(rows))
print("Total sign classes:", len(word_counts))

print("\n--- Videos per sign ---")
for word, count in sorted(word_counts.items()):
    print(f"{word:15} : {count}")

print("\n--- Review status ---")
for status, count in review_counts.items():
    print(f"{status}: {count}")

print("\n--- Original dataset sources ---")
for source, count in source_counts.items():
    print(f"{source}: {count}")

print("\n--- License information ---")
for license_name, count in license_counts.items():
    print(f"{license_name}: {count}")

print("\n--- Missing video files ---")
print("Missing:", len(missing_videos))

for path in missing_videos[:10]:
    print(path)

print("\n========== INSPECTION COMPLETE ==========")
