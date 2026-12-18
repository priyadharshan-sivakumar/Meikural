
import csv
import cv2
import mediapipe as mp

from pathlib import Path

# Project paths
DATASET_DIR = Path("data/raw/isl_isolated_40words")
CSV_FILE = DATASET_DIR / "metadata.csv"
MODEL_PATH = Path("models/hand_landmarker.task")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "hello_landmarks.csv"

# Check required files
if not CSV_FILE.exists():
    raise FileNotFoundError("Dataset metadata.csv not found.")

if not MODEL_PATH.exists():
    raise FileNotFoundError("hand_landmarker.task not found.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Find one accepted HELLO video
video_path = None

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if (
            row["word"].strip().lower() == "hello"
            and row["review_status"].strip().lower() == "accepted"
        ):
            video_path = DATASET_DIR / row["video_path"]
            break

if video_path is None:
    raise ValueError("No accepted HELLO video found.")

print("Selected video:", video_path)

# MediaPipe configuration
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH.resolve())
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)

# Prepare CSV column names
columns = [
    "label",
    "frame_index",
    "timestamp_ms",
    "left_present"
]

for i in range(21):
    columns.extend([
        f"left_x{i}",
        f"left_y{i}",
        f"left_z{i}"
    ])

columns.append("right_present")

for i in range(21):
    columns.extend([
        f"right_x{i}",
        f"right_y{i}",
        f"right_z{i}"
    ])

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the selected video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

frame_index = 0
frames_with_hands = 0

print("\nStarting landmark extraction...")

try:
    with HandLandmarker.create_from_options(options) as landmarker:

        with open(
            OUTPUT_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as output:

            writer = csv.writer(output)
            writer.writerow(columns)

            while True:
                success, frame = cap.read()

                if not success:
                    break

                # Convert BGR image to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                # Convert frame into MediaPipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                # Generate increasing video timestamps
                timestamp_ms = int(frame_index * 1000 / fps)

                # Detect hand landmarks
                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                # Initialize empty hand features
                left_hand = [0.0] * 63
                right_hand = [0.0] * 63

                left_present = 0
                right_present = 0

                # Read detected hands
                for hand_index, landmarks in enumerate(
                    result.hand_landmarks
                ):

                    hand_side = (
                        result.handedness[hand_index][0].category_name
                    )

                    coordinates = []

                    for point in landmarks:
                        coordinates.extend([
                            point.x,
                            point.y,
                            point.z
                        ])

                    if hand_side == "Left" and not left_present:
                        left_hand = coordinates
                        left_present = 1

                    elif hand_side == "Right" and not right_present:
                        right_hand = coordinates
                        right_present = 1

                if left_present or right_present:
                    frames_with_hands += 1

                # Save one row for each video frame
                row = [
                    "HELLO",
                    frame_index,
                    timestamp_ms,
                    left_present
                ]

                row.extend(left_hand)

                row.append(right_present)
                row.extend(right_hand)

                writer.writerow(row)

                frame_index += 1

finally:
    cap.release()

print("\n========== EXTRACTION REPORT ==========")
print("Sign:", "HELLO")
print("Total frames processed:", frame_index)
print("Frames with detected hands:", frames_with_hands)
print("Frames without detected hands:", frame_index - frames_with_hands)
print("Output file:", OUTPUT_FILE.resolve())
print("=======================================")
