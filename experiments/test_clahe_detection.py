
import cv2
import mediapipe as mp
from pathlib import Path

# -------------------------------
# SIGNOVA: CLAHE Detection Test
# -------------------------------

VIDEO_PATH = Path(
    "data/raw/isl_isolated_40words/father/"
    "father__ISL500__00434__Father__session157__clip032.mp4"
)

MODEL_PATH = Path("models/hand_landmarker.task")

NUM_HANDS = 2

# MediaPipe Tasks setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def enhance_brightness(frame):
    """Improve local contrast using CLAHE."""

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    enhanced_frame = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    return enhanced_frame


def count_hand_detections(enhance=False):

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

            # Apply CLAHE only in enhanced test
            if enhance:
                frame = enhance_brightness(frame)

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


# -------------------------------
# Run comparison
# -------------------------------

print("\nSIGNOVA CLAHE EXPERIMENT")
print("-------------------------------")

if not VIDEO_PATH.exists():
    print("ERROR: Video file not found:", VIDEO_PATH)

elif not MODEL_PATH.exists():
    print("ERROR: MediaPipe model not found:", MODEL_PATH)

else:

    print("\nTesting original video...")

    original = count_hand_detections(enhance=False)

    print("\nTesting CLAHE-enhanced video...")

    enhanced = count_hand_detections(enhance=True)

    if original and enhanced:

        print("\n========== RESULTS ==========")

        print(
            f"Original:  {original[1]}/{original[0]} "
            f"frames detected ({original[2]:.2f}%)"
        )

        print(
            f"Enhanced:  {enhanced[1]}/{enhanced[0]} "
            f"frames detected ({enhanced[2]:.2f}%)"
        )

        improvement = enhanced[2] - original[2]

        print(
            f"\nDetection rate difference: "
            f"{improvement:+.2f} percentage points"
        )

        if improvement > 0:
            print("CLAHE improved hand detection.")
        elif improvement < 0:
            print("CLAHE reduced hand detection.")
        else:
            print("No change in hand detection.")

        print("\nExperiment completed.")
