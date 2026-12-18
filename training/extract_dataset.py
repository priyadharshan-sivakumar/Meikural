
import csv
import cv2
import mediapipe as mp

from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

DATASET_DIR = Path("data/raw/isl_isolated_40words")
CSV_FILE = DATASET_DIR / "metadata.csv"
MODEL_PATH = Path("models/hand_landmarker.task")

OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "landmarks_all.csv"

# First test only 10 videos.
# Later, change this to None to process all accepted videos.
MAX_VIDEOS = None

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

if not CSV_FILE.exists():
    raise FileNotFoundError("Dataset metadata.csv not found.")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Hand Landmarker model not found.")

# ==========================================
# 3. READ ACCEPTED VIDEO RECORDS
# ==========================================

accepted_videos = []

with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["review_status"].strip().lower() == "accepted":
            accepted_videos.append(row)

if MAX_VIDEOS is not None:
    accepted_videos = accepted_videos[:MAX_VIDEOS]

print("SIGNOVA Batch Extraction")
print("------------------------")
print("Videos selected:", len(accepted_videos))

# ==========================================
# 4. MEDIAPIPE CONFIGURATION
# ==========================================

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

# ==========================================
# 5. PREPARE CSV COLUMNS
# ==========================================

columns = [
    "label",
    "video_path",
    "dataset",
    "signer",
    "license",
    "split",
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

# ==========================================
# 6. EXTRACTION COUNTERS
# ==========================================

total_videos = 0
failed_videos = 0
total_frames = 0
frames_with_hands = 0

# ==========================================
# 7. PROCESS VIDEOS
# ==========================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as output:

    writer = csv.writer(output)
    writer.writerow(columns)

    for video_number, record in enumerate(
        accepted_videos,
        start=1
    ):

        relative_path = Path(record["video_path"])
        video_path = DATASET_DIR / relative_path

        print(
            f"\n[{video_number}/{len(accepted_videos)}] "
            f"Processing: {record['word']}"
        )

        if not video_path.is_file():
            print("Video file missing. Skipping.")
            failed_videos += 1
            continue

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            print("Could not open video. Skipping.")
            failed_videos += 1
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 30.0

        frame_index = 0
        video_hand_frames = 0

        try:
            # Create a fresh tracker for each video.
            # This prevents tracking state from carrying
            # over from the previous video.
            with HandLandmarker.create_from_options(
                options
            ) as landmarker:

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    # Convert BGR to RGB
                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    # Convert to MediaPipe image
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )

                    timestamp_ms = int(
                        frame_index * 1000 / fps
                    )

                    result = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )

                    # Empty hand features
                    left_hand = [0.0] * 63
                    right_hand = [0.0] * 63

                    left_present = 0
                    right_present = 0

                    # Extract both hands
                    for hand_index, landmarks in enumerate(
                        result.hand_landmarks
                    ):

                        hand_side = (
                            result.handedness[hand_index][0]
                            .category_name
                        )

                        coordinates = []

                        for point in landmarks:
                            coordinates.extend([
                                point.x,
                                point.y,
                                point.z
                            ])

                        if (
                            hand_side == "Left"
                            and left_present == 0
                        ):
                            left_hand = coordinates
                            left_present = 1

                        elif (
                            hand_side == "Right"
                            and right_present == 0
                        ):
                            right_hand = coordinates
                            right_present = 1

                    if left_present or right_present:
                        video_hand_frames += 1
                        frames_with_hands += 1

                    # Prepare CSV row
                    row = [
                        record["word"],
                        record["video_path"],
                        record["dataset"],
                        record["signer"],
                        record["license"],
                        record["split"],
                        frame_index,
                        timestamp_ms,
                        left_present
                    ]

                    row.extend(left_hand)

                    row.append(right_present)
                    row.extend(right_hand)

                    writer.writerow(row)

                    frame_index += 1
                    total_frames += 1

        except Exception as error:
            print("Error processing video:", error)
            failed_videos += 1

        else:
            total_videos += 1

            print("Frames processed:", frame_index)
            print("Frames with hands:", video_hand_frames)

        finally:
            cap.release()

        # Save progress after each video
        output.flush()

# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n========== SIGNOVA REPORT ==========")
print("Videos selected:", len(accepted_videos))
print("Videos completed:", total_videos)
print("Videos failed:", failed_videos)
print("Total frames processed:", total_frames)
print("Frames with hands:", frames_with_hands)
print("Output file:", OUTPUT_FILE.resolve())
print("====================================")
