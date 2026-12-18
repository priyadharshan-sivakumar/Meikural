
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pickle

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = Path("models/signova_svm_detected.pkl")
LANDMARK_MODEL = Path("models/hand_landmarker.task")
MANIFEST_PATH = Path("data/processed/isl500_split_manifest.csv")

SEQUENCE_LENGTH = 30

print("SIGNOVA - DETECTED-FRAME VIDEO PREDICTION")
print("=" * 55)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading detected-frame SVM model...")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")

# --------------------------------------------------
# SELECT SAME TEST VIDEO
# --------------------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)

test_videos = manifest[
    (manifest["split"] == "test") &
    (manifest["label"] == "drink")
]

if test_videos.empty:
    raise ValueError("No drink video found in the test split.")

sample = test_videos.iloc[0]

actual_label = str(sample["label"])

video_path = (
    Path("data/raw/isl_isolated_40words") /
    sample["video_path"]
)

if not video_path.exists():
    raise FileNotFoundError(
        f"Video not found: {video_path}"
    )

print("\nSelected test video:", video_path)
print("Actual sign:", actual_label)

# --------------------------------------------------
# INITIALIZE MEDIAPIPE
# --------------------------------------------------

print("\nExtracting hand landmarks...")

base_options = python.BaseOptions(
    model_asset_path=str(LANDMARK_MODEL)
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open test video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

all_features = []
frame_index = 0
detected_frames = 0

with vision.HandLandmarker.create_from_options(options) as detector:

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

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # 128 features per frame
        frame_features = np.zeros(
            128,
            dtype=np.float32
        )

        if result.hand_landmarks:

            for hand_index, hand_landmarks in enumerate(
                result.hand_landmarks
            ):

                handedness = result.handedness[hand_index][0].category_name

                if handedness == "Left":
                    start = 2

                    frame_features[0] = 1

                else:
                    start = 65

                    frame_features[1] = 1

                coords = np.array(
                    [
                        [lm.x, lm.y, lm.z]
                        for lm in hand_landmarks
                    ],
                    dtype=np.float32
                )

                x_values = coords[:, 0]
                y_values = coords[:, 1]
                z_values = coords[:, 2]

                frame_features[start:start + 21] = x_values
                frame_features[start + 21:start + 42] = y_values
                frame_features[start + 42:start + 63] = z_values

        if (
            frame_features[0] == 1 or
            frame_features[1] == 1
        ):
            detected_frames += 1

        all_features.append(frame_features)

        frame_index += 1

cap.release()

# --------------------------------------------------
# SELECT DETECTED FRAMES
# --------------------------------------------------

features = np.array(
    all_features,
    dtype=np.float32
)

if len(features) == 0:
    raise RuntimeError("No video frames were extracted.")

detected_mask = (
    (features[:, 0] > 0.5) |
    (features[:, 1] > 0.5)
)

detected_indices = np.flatnonzero(
    detected_mask
)

if len(detected_indices) == 0:
    raise RuntimeError(
        "No hands detected in this video. Cannot predict."
    )

selected_indices = np.linspace(
    0,
    len(detected_indices) - 1,
    SEQUENCE_LENGTH
).round().astype(int)

frame_indices = detected_indices[selected_indices]

sequence = features[frame_indices]

print("\nVIDEO EXTRACTION REPORT")
print("-" * 55)

print("Total frames:", len(features))
print("Frames with detected hands:", detected_frames)
print("Selected detected frames:", len(sequence))
print("Sequence shape:", sequence.shape)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

X = sequence.reshape(1, -1)

predicted_label = model.predict(X)[0]

print("\n" + "=" * 55)
print("SIGNOVA PREDICTION RESULT")
print("=" * 55)

print("Actual sign:    ", actual_label)
print("Predicted sign: ", predicted_label)

if predicted_label == actual_label:

    print("\nRESULT: CORRECT PREDICTION")

else:

    print("\nRESULT: INCORRECT PREDICTION")

print("=" * 55)

# --------------------------------------------------
# DISPLAY VIDEO
# --------------------------------------------------

print("\nPlaying video.")
print("Press Q to close the video window.")

cap = cv2.VideoCapture(str(video_path))

while True:

    success, frame = cap.read()

    if not success:
        break

    cv2.putText(
        frame,
        f"Actual: {actual_label}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Predicted: {predicted_label}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if predicted_label == actual_label else (0, 0, 255),
        2
    )

    cv2.imshow(
        "SIGNOVA - Detected Frame Prediction",
        frame
    )

    if cv2.waitKey(25) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("\nSIGNOVA video prediction completed!")
