
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# =====================================
# SIGNOVA: GAMMA CORRECTION EXPERIMENT
# =====================================

VIDEO_PATH = Path(
    "data/raw/isl_isolated_40words/father/"
    "father__ISL500__00434__Father__session157__clip032.mp4"
)

MODEL_PATH = Path("models/hand_landmarker.task")

NUM_HANDS = 2

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def apply_gamma(frame, gamma):

    # Build a lookup table for brightness correction
    inverse_gamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** inverse_gamma) * 255
        for i in range(256)
    ]).clip(0, 255).astype("uint8")

    return cv2.LUT(frame, table)


def test_detection(gamma=None):

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    total_frames = 0
    detected_frames = 0

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=NUM_HANDS
    )

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            # Apply gamma correction if requested
            if gamma is not None:
                frame = apply_gamma(frame, gamma)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                (total_frames - 1) * 1000 / fps
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if result.hand_landmarks:
                detected_frames += 1

    cap.release()

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames > 0 else 0
    )

    return total_frames, detected_frames, detection_rate


# =====================================
# RUN EXPERIMENT
# =====================================

print("\nSIGNOVA GAMMA CORRECTION EXPERIMENT")
print("====================================")

if not VIDEO_PATH.exists():
    print("ERROR: Video not found:", VIDEO_PATH)

elif not MODEL_PATH.exists():
    print("ERROR: MediaPipe model not found:", MODEL_PATH)

else:

    results = {}

    experiments = [
        ("Original", None),
        ("Gamma 0.7", 0.7),
        ("Gamma 0.5", 0.5)
    ]

    for name, gamma in experiments:

        print(f"\nTesting {name}...")

        result = test_detection(gamma)

        if result is None:
            print("Experiment failed.")
            break

        results[name] = result

        print(
            f"{name}: {result[1]}/{result[0]} "
            f"frames detected ({result[2]:.2f}%)"
        )

    if len(results) == 3:

        print("\n========== FINAL COMPARISON ==========")

        original_rate = results["Original"][2]

        for name, result in results.items():

            difference = result[2] - original_rate

            print(
                f"{name:12} : {result[2]:.2f}% "
                f"({difference:+.2f} percentage points)"
            )

        best_name = max(
            results,
            key=lambda name: results[name][2]
        )

        print("\nBest result:", best_name)
        print("Experiment completed!")
