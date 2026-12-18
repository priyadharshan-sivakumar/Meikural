
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import joblib

from pathlib import Path

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

MODEL_FILE = Path("models/signova_svm.pkl")

HAND_MODEL_FILE = Path("models/hand_landmarker.task")

MANIFEST_FILE = Path(
    "data/processed/isl500_split_manifest.csv"
)

DATASET_DIR = Path(
    "data/raw/isl_isolated_40words"
)

NUM_FRAMES = 30

print("SIGNOVA - VIDEO SIGN PREDICTION")
print("=" * 50)


# --------------------------------------------------
# STEP 1: LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained SVM model...")

model = joblib.load(MODEL_FILE)

print("SVM model loaded successfully!")


# --------------------------------------------------
# STEP 2: SELECT A HELD-OUT TEST VIDEO
# --------------------------------------------------

manifest = pd.read_csv(MANIFEST_FILE)

test_videos = manifest[
    manifest["split"].astype(str).str.lower() == "test"
]

if test_videos.empty:
    raise ValueError("No test videos found in the manifest.")

sample = test_videos.iloc[0]

actual_label = str(sample["label"])

video_path = Path(str(sample["video_path"]))

if not video_path.is_absolute():
    if not video_path.exists():
        video_path = DATASET_DIR / video_path

if not video_path.exists():
    raise FileNotFoundError(
        f"Video not found: {video_path}"
    )

print("\nSelected test video:", video_path)
print("Actual sign:", actual_label)


# --------------------------------------------------
# STEP 3: INITIALIZE MEDIAPIPE
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions

HandLandmarker = mp.tasks.vision.HandLandmarker

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(HAND_MODEL_FILE)
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2
)


# --------------------------------------------------
# STEP 4: EXTRACT LANDMARKS FROM VIDEO
# --------------------------------------------------

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the input video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

frame_features = []

frame_index = 0
previous_timestamp = -1
frames_with_hands = 0

print("\nExtracting hand landmarks...")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            frame_index * 1000 / fps
        )

        timestamp_ms = max(
            timestamp_ms,
            previous_timestamp + 1
        )

        previous_timestamp = timestamp_ms

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # 128 features per frame
        features = np.zeros(128, dtype=np.float32)

        left_present = False
        right_present = False

        if result.hand_landmarks:

            for hand_landmarks, handedness in zip(
                result.hand_landmarks,
                result.handedness
            ):

                hand_label = (
                    handedness[0].category_name.lower()
                )

                x_values = [
                    landmark.x for landmark in hand_landmarks
                ]

                y_values = [
                    landmark.y for landmark in hand_landmarks
                ]

                z_values = [
                    landmark.z for landmark in hand_landmarks
                ]

                coordinates = np.array(
                    x_values + y_values + z_values,
                    dtype=np.float32
                )

                if hand_label == "left":

                    features[0] = 1.0
                    features[2:65] = coordinates
                    left_present = True

                elif hand_label == "right":

                    features[1] = 1.0
                    features[65:128] = coordinates
                    right_present = True

        if left_present or right_present:
            frames_with_hands += 1

        frame_features.append(features)

        frame_index += 1

cap.release()


# --------------------------------------------------
# STEP 5: PREPARE 30-FRAME SEQUENCE
# --------------------------------------------------

if len(frame_features) == 0:
    raise ValueError("No frames were extracted from the video.")

all_features = np.array(
    frame_features,
    dtype=np.float32
)

print("\nVIDEO EXTRACTION REPORT")
print("Total frames:", len(all_features))
print("Frames with detected hands:", frames_with_hands)

# Select 30 evenly spaced frames
sample_indices = np.linspace(
    0,
    len(all_features) - 1,
    NUM_FRAMES
).astype(int)

sequence = all_features[sample_indices]

print("Selected frames:", len(sequence))
print("Sequence shape:", sequence.shape)


# --------------------------------------------------
# STEP 6: PREDICT SIGN
# --------------------------------------------------

# 30 frames x 128 features = 3840 features
X_input = sequence.reshape(1, -1)

prediction = model.predict(X_input)

predicted_label = str(prediction[0])


# --------------------------------------------------
# STEP 7: DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 50)
print("SIGNOVA PREDICTION RESULT")
print("=" * 50)

print("Actual sign:    ", actual_label)
print("Predicted sign: ", predicted_label)

if predicted_label == actual_label:
    print("\nRESULT: CORRECT PREDICTION!")
else:
    print("\nRESULT: INCORRECT PREDICTION")

print("=" * 50)


# --------------------------------------------------
# STEP 8: PLAY VIDEO WITH PREDICTION
# --------------------------------------------------

cap = cv2.VideoCapture(str(video_path))

print("\nPlaying video.")
print("Press Q to close the video window.")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    cv2.putText(
        frame,
        f"Predicted: {predicted_label}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Actual: {actual_label}",
        (15, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "SIGNOVA - Sign Recognition",
        frame
    )

    if cv2.waitKey(30) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nSIGNOVA video prediction completed!")
