
import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================
# SIGNOVA: LANDMARK MOVEMENT VISUALIZER
# =====================================

VIDEO_PATH = Path(
    "data/raw/isl_isolated_40words/father/"
    "father__ISL500__00434__Father__session157__clip032.mp4"
)

MODEL_PATH = Path("models/hand_landmarker.task")

FPS_FALLBACK = 30.0

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def main():

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = FPS_FALLBACK

    timestamps = []
    detected = []

    # Landmark indices:
    # 0 = Wrist
    # 8 = Index fingertip
    # 12 = Middle fingertip

    landmark_indices = {
        "Wrist": 0,
        "Index fingertip": 8,
        "Middle fingertip": 12
    }

    trajectories = {
        name: {"x": [], "y": []}
        for name in landmark_indices
    }

    options = HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2
    )

    total_frames = 0

    with HandLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:
                break

            total_frames += 1

            timestamp = (total_frames - 1) / fps
            timestamps.append(timestamp)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            result = landmarker.detect_for_video(
                mp_image,
                int(timestamp * 1000)
            )

            if result.hand_landmarks:

                # Use the first detected hand consistently.
                hand = result.hand_landmarks[0]

                detected.append(1)

                for name, index in landmark_indices.items():

                    point = hand[index]

                    trajectories[name]["x"].append(point.x)
                    trajectories[name]["y"].append(point.y)

            else:

                detected.append(0)

                for name in landmark_indices:
                    trajectories[name]["x"].append(np.nan)
                    trajectories[name]["y"].append(np.nan)

    cap.release()

    # =====================================
    # PLOT 1: HAND DETECTION
    # =====================================

    plt.figure(figsize=(12, 4))

    plt.step(
        timestamps,
        detected,
        where="post",
        label="Hand detected"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Detection (0 or 1)")
    plt.title("SIGNOVA - Hand Detection Over Time")
    plt.yticks([0, 1], ["Not detected", "Detected"])
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # =====================================
    # PLOT 2: LANDMARK X MOVEMENT
    # =====================================

    plt.figure(figsize=(12, 5))

    for name in landmark_indices:

        plt.plot(
            timestamps,
            trajectories[name]["x"],
            label=name
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized X coordinate")
    plt.title("SIGNOVA - Landmark Horizontal Movement")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # =====================================
    # PLOT 3: LANDMARK Y MOVEMENT
    # =====================================

    plt.figure(figsize=(12, 5))

    for name in landmark_indices:

        plt.plot(
            timestamps,
            trajectories[name]["y"],
            label=name
        )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized Y coordinate")
    plt.title("SIGNOVA - Landmark Vertical Movement")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print("\n========== SUMMARY ==========")
    print("Total frames:", total_frames)
    print("Detected frames:", sum(detected))
    print(
        "Detection rate:",
        round(sum(detected) / total_frames * 100, 2),
        "%"
    )

    print("\nLandmark movement graphs generated.")


if __name__ == "__main__":

    if not VIDEO_PATH.exists():
        print("ERROR: Video not found:", VIDEO_PATH)

    elif not MODEL_PATH.exists():
        print("ERROR: Model not found:", MODEL_PATH)

    else:
        main()
