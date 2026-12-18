
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# ==========================================
# SIGNOVA: LANDMARK STABILITY DIAGNOSTIC
# ==========================================

VIDEO_PATH = Path(
    "data/raw/isl_isolated_40words/father/"
    "father__ISL500__00434__Father__session157__clip032.mp4"
)

MODEL_PATH = Path("models/hand_landmarker.task")

NUM_HANDS = 2

# A diagnostic threshold, not a proven error threshold.
# Landmark speed is measured in normalized image units/second.
JUMP_THRESHOLD = 1.5

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def analyse_video():

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print("ERROR: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    total_frames = 0
    frames_with_hands = 0

    # Store the previous detection for each MediaPipe hand label.
    previous = {}

    # Store movement measurements separately for each hand.
    movement_data = {
        "Left": [],
        "Right": []
    }

    detection_counts = {
        "Left": 0,
        "Right": 0
    }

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

            if not result.hand_landmarks:
                continue

            frames_with_hands += 1

            for index, landmarks in enumerate(
                result.hand_landmarks
            ):

                # Get MediaPipe handedness label.
                handedness = result.handedness[index]

                if not handedness:
                    continue

                hand_label = handedness[0].category_name

                if hand_label not in movement_data:
                    continue

                detection_counts[hand_label] += 1

                # Convert 21 landmarks into an array.
                current_points = np.array([
                    [point.x, point.y, point.z]
                    for point in landmarks
                ])

                current_time = timestamp_ms / 1000.0

                if hand_label in previous:

                    old_points, old_time = previous[hand_label]

                    time_difference = current_time - old_time

                    if time_difference > 0:

                        # Distance moved by each landmark.
                        distances = np.linalg.norm(
                            current_points - old_points,
                            axis=1
                        )

                        # Average movement of all 21 landmarks.
                        average_distance = np.mean(distances)

                        # Highest landmark movement.
                        maximum_distance = np.max(distances)

                        # Movement speed per second.
                        speed = (
                            average_distance / time_difference
                        )

                        movement_data[hand_label].append({
                            "average_distance": average_distance,
                            "maximum_distance": maximum_distance,
                            "speed": speed,
                            "time_gap": time_difference
                        })

                previous[hand_label] = (
                    current_points,
                    current_time
                )

    cap.release()

    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\n========== VIDEO INFORMATION ==========")

    print("Total frames:", total_frames)
    print("Video FPS:", round(fps, 2))
    print("Frames with hands:", frames_with_hands)

    detection_rate = (
        frames_with_hands / total_frames * 100
        if total_frames else 0
    )

    print("Hand detection rate:", round(detection_rate, 2), "%")

    print("\n========== HAND DETECTION COUNTS ==========")

    for hand in ["Left", "Right"]:
        print(
            hand,
            "detections:",
            detection_counts[hand]
        )

    print("\n========== LANDMARK MOVEMENT ==========")

    for hand in ["Left", "Right"]:

        measurements = movement_data[hand]

        print(f"\n{hand} hand")

        if not measurements:
            print("Not enough consecutive detections.")
            continue

        average_values = [
            item["average_distance"]
            for item in measurements
        ]

        maximum_values = [
            item["maximum_distance"]
            for item in measurements
        ]

        speed_values = [
            item["speed"]
            for item in measurements
        ]

        gaps = [
            item["time_gap"]
            for item in measurements
        ]

        jump_count = sum(
            speed > JUMP_THRESHOLD
            for speed in speed_values
        )

        print("Consecutive detection pairs:", len(measurements))

        print(
            "Average landmark displacement:",
            round(float(np.mean(average_values)), 5)
        )

        print(
            "95th percentile displacement:",
            round(float(np.percentile(average_values, 95)), 5)
        )

        print(
            "Average maximum landmark displacement:",
            round(float(np.mean(maximum_values)), 5)
        )

        print(
            "Average landmark speed:",
            round(float(np.mean(speed_values)), 5),
            "image units/second"
        )

        print(
            "95th percentile speed:",
            round(float(np.percentile(speed_values, 95)), 5)
        )

        print(
            "Detection time gaps:",
            round(float(np.mean(gaps)), 4),
            "seconds on average"
        )

        print(
            "High-movement pairs (above diagnostic threshold):",
            jump_count
        )

    print("\nDiagnostic completed.")


# ==========================================
# MAIN
# ==========================================

if not VIDEO_PATH.exists():
    print("ERROR: Video file not found:", VIDEO_PATH)

elif not MODEL_PATH.exists():
    print("ERROR: MediaPipe model not found:", MODEL_PATH)

else:
    analyse_video()
