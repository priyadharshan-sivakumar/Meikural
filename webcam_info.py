
import cv2
import time

camera = cv2.VideoCapture(0)

# Request lightweight resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("Webcam not detected!")
    exit()

previous_time = time.time()
first_frame = True

while True:
    success, frame = camera.read()

    if not success:
        break

    # Get image dimensions
    height, width, channels = frame.shape

    if first_frame:
        print("Frame width:", width)
        print("Frame height:", height)
        print("Color channels:", channels)
        first_frame = False

    # Calculate FPS
    current_time = time.time()
    fps = 1 / max(current_time - previous_time, 0.000001)
    previous_time = current_time

    # Display information
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("SIGNOVA - Frame Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
