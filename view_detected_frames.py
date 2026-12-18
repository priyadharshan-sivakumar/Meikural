
import cv2
import pandas as pd
from pathlib import Path

csv_file = Path("data/processed/hello_landmarks.csv")
video_file = Path(
    "data/raw/isl_isolated_40words/hello/"
    "hello__ISL500__00087__Hello__session101__clip021.mp4"
)

df = pd.read_csv(csv_file)

detected = df[
    (df["left_present"] == 1) |
    (df["right_present"] == 1)
]

if detected.empty:
    print("No detected frames found.")
    raise SystemExit

cap = cv2.VideoCapture(str(video_file))

print("Press N for next detected frame.")
print("Press Q to quit.")

try:
    for _, row in detected.iterrows():

        frame_number = int(row["frame_index"])

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            continue

        label = (
            f"Frame: {frame_number} | "
            f"Left: {int(row['left_present'])} | "
            f"Right: {int(row['right_present'])}"
        )

        cv2.putText(
            frame,
            label,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.imshow("SIGNOVA - Detected Frames", frame)

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Inspection completed.")
