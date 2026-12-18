
import cv2

# Open default webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Webcam not detected!")
    exit()

print("SIGNOVA webcam started!")

while True:
    success, frame = camera.read()

    if not success:
        print("Failed to capture frame")
        break

    cv2.imshow("SIGNOVA - Live Webcam", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("Webcam closed successfully!")
