
import csv
import cv2
from pathlib import Path

DATASET_DIR = Path("data/raw/isl_isolated_40words")
CSV_FILE = DATASET_DIR / "metadata.csv"

# Find one accepted HELLO video
selected_video = None

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if (
            row["word"].strip().lower() == "hello"
            and row["review_status"].strip().lower() == "accepted"
        ):
            selected_video = row
            break

if selected_video is None:
    print("No accepted HELLO video found.")
    raise SystemExit

video_path = DATASET_DIR / selected_video["video_path"]

print("SIGNOVA - Video Inspection")
print("--------------------------")
print("Sign label:", selected_video["word"])
print("Dataset source:", selected_video["dataset"])
print("Signer:", selected_video["signer"])
print("License:", selected_video["license"])
print("Video path:", video_path)

if not video_path.exists():
    print("ERROR: Video file not found.")
    raise SystemExit

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("ERROR: OpenCV could not open this video.")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("\nVideo information:")
print("FPS:", fps)
print("Total frames:", frame_count)
print("Resolution:", width, "x", height)

print("\nPress Q to close the video.")

try:
    while True:
        success, frame = cap.read()

        if not success:
            break

        cv2.imshow("SIGNOVA - HELLO Video", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\nVideo inspection completed.")
