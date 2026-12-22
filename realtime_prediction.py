import os
import re
import time
import shutil
import threading
import subprocess
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from signova_features import transform_sequences
from isl_translator import translate_gloss_hybrid
from emotion_tracker import MeiEmotionTracker
from prediction_gate import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN,
    UNKNOWN_LABEL,
    gate_predictions,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "signova_et_v5.pkl"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
FACE_MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

SEQUENCE_LENGTH = 30
MIN_GESTURE_FRAMES = 8
MAX_GESTURE_FRAMES = 90
END_NO_HAND_FRAMES = 8
NUM_HANDS = 2

MIN_SENTENCE_CONFIDENCE = DEFAULT_MIN_CONFIDENCE
MIN_TOP2_MARGIN = DEFAULT_MIN_MARGIN
SPEAK_EACH_WORD = True

CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

FOREHEAD_LINE_RATIO = 0.32
CHEEK_LINE_RATIO = 0.52
BOTTOM_TRIM_Y = 0.82

POWERSHELL_EXE = shutil.which("powershell") or os.path.join(
    os.environ.get("SystemRoot", r"C:\Windows"),
    "System32",
    "WindowsPowerShell",
    "v1.0",
    "powershell.exe",
)


def speak_text_async(text: str, win_rate: int = 0):
    clean_text = re.sub(r"[^a-zA-Z0-9\s.,?!]", "", str(text)).strip()
    if not clean_text or not os.path.exists(POWERSHELL_EXE):
        return

    def _worker():
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$synth.Rate = {int(win_rate)}; "
            f"$synth.Speak('{clean_text}')"
        )
        try:
            subprocess.run(
                [POWERSHELL_EXE, "-NoProfile", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as err:
            print(f"[TTS Warning] {err}")

    threading.Thread(target=_worker, daemon=True).start()


print("Loading MeiKural v4 model...")
artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
classes = artifact["classes"]
print(f"Model loaded successfully! ({len(classes)} classes)")

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
    running_mode=RunningMode.VIDEO,
    num_hands=NUM_HANDS,
)


def extract_features(result):
    left_hand = np.zeros(63, dtype=np.float32)
    right_hand = np.zeros(63, dtype=np.float32)
    left_present = 0.0
    right_present = 0.0

    if result.hand_landmarks:
        for index, hand_landmarks in enumerate(result.hand_landmarks):
            hand_label = result.handedness[index][0].category_name
            coords = np.array(
                [pt.x for pt in hand_landmarks]
                + [pt.y for pt in hand_landmarks]
                + [pt.z for pt in hand_landmarks],
                dtype=np.float32,
            )
            if hand_label == "Left":
                left_hand = coords
                left_present = 1.0
            elif hand_label == "Right":
                right_hand = coords
                right_present = 1.0

    return np.concatenate([
        np.array([left_present, right_present], dtype=np.float32),
        left_hand,
        right_hand,
    ])


def trim_entry_exit_frames(gesture_frames):
    active_indices = []
    for idx, feat in enumerate(gesture_frames):
        left_active = (feat[0] > 0.5) and (feat[23] <= BOTTOM_TRIM_Y)
        right_active = (feat[1] > 0.5) and (feat[86] <= BOTTOM_TRIM_Y)
        if left_active or right_active:
            active_indices.append(idx)

    if len(active_indices) >= MIN_GESTURE_FRAMES:
        return gesture_frames[active_indices[0] : active_indices[-1] + 1]
    return gesture_frames


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    emotion_tracker = MeiEmotionTracker(FACE_MODEL_PATH)
    gesture_frames = []
    no_hand_streak = 0
    last_prediction = "None yet"
    last_confidence = 0.0
    sentence_words = []
    translated_sentence = ""
    last_timestamp_ms = 0
    frame_idx = 0

    print("\nStarting MeiKural v4 Sentence, Expression & Voice Mode...")
    print("Controls: [ENTER] Speak Sentence | [BACKSPACE] Undo | [C] Clear | [Q] Quit\n")

    def finalize_gesture():
        nonlocal last_prediction, last_confidence, translated_sentence

        if len(gesture_frames) < MIN_GESTURE_FRAMES:
            gesture_frames.clear()
            return

        trimmed = trim_entry_exit_frames(gesture_frames)
        indices = np.linspace(0, len(trimmed) - 1, SEQUENCE_LENGTH).round().astype(int)
        seq_array = np.array([trimmed[i] for i in indices], dtype=np.float32)

        features = transform_sequences(seq_array)
        probs = model.predict_proba(features)[0]
        top3_idx = np.argsort(probs)[::-1][:3]

        preds = [
            {"label": str(classes[i]), "confidence": float(probs[i])}
            for i in top3_idx
        ]
        decision = gate_predictions(
            preds,
            min_conf=MIN_SENTENCE_CONFIDENCE,
            min_margin=MIN_TOP2_MARGIN,
        )
        last_prediction = decision.label if decision.accepted else UNKNOWN_LABEL
        last_confidence = decision.confidence

        if decision.accepted:
            sentence_words.append(last_prediction)
            translated_sentence = ""
            if SPEAK_EACH_WORD:
                prosody = emotion_tracker.get_prosody()
                speak_text_async(last_prediction, prosody["win_rate"])

        gesture_frames.clear()

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
            last_timestamp_ms = timestamp_ms
            frame_idx += 1

            if emotion_tracker.enabled and (frame_idx % 2 == 0):
                emotion_tracker.update(mp_image, timestamp_ms)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            features = extract_features(result)
            hand_detected = (features[0] > 0.5) or (features[1] > 0.5)

            if hand_detected:
                no_hand_streak = 0
                gesture_frames.append(features)
                if len(gesture_frames) >= MAX_GESTURE_FRAMES:
                    finalize_gesture()
            else:
                if len(gesture_frames) > 0:
                    no_hand_streak += 1
                    if no_hand_streak >= END_NO_HAND_FRAMES:
                        finalize_gesture()
                        no_hand_streak = 0

            h, w, _ = frame.shape
            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    for lm in hand_landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 3, (212, 245, 0), -1)

            display = cv2.flip(frame, 1)
            display = cv2.resize(display, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

            forehead_y = int(DISPLAY_HEIGHT * FOREHEAD_LINE_RATIO)
            cheek_y = int(DISPLAY_HEIGHT * CHEEK_LINE_RATIO)
            cv2.line(display, (0, forehead_y), (DISPLAY_WIDTH, forehead_y), (110, 110, 110), 1)
            cv2.line(display, (0, cheek_y), (DISPLAY_WIDTH, cheek_y), (110, 110, 110), 1)

            cv2.rectangle(display, (0, 0), (DISPLAY_WIDTH, 98), (18, 18, 24), -1)
            pred_text = (
                f"MeiKural: {last_prediction} ({last_confidence*100:.0f}%)"
                if last_confidence > 0
                else f"MeiKural: {last_prediction}"
            )
            status_text = (
                f"Recording: {len(gesture_frames)}f | Mei: {emotion_tracker.current_emotion}"
                if gesture_frames
                else f"Ready | Mei: {emotion_tracker.current_emotion}"
            )
            cv2.putText(display, pred_text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 250, 252), 2)
            cv2.putText(display, status_text, (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (74, 110, 255), 1)

            gloss_line = "Gloss: " + (" ".join(sentence_words[-8:]) if sentence_words else "[empty]")
            cv2.putText(display, gloss_line, (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 107, 126), 1)

            if translated_sentence:
                cv2.rectangle(display, (0, DISPLAY_HEIGHT - 44), (DISPLAY_WIDTH, DISPLAY_HEIGHT), (18, 18, 24), -1)
                cv2.putText(
                    display,
                    f"English: {translated_sentence}",
                    (12, DISPLAY_HEIGHT - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 245, 212),
                    2,
                )

            cv2.imshow("MeiKural - Real-Time Sign & Voice Translator", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == 13 and sentence_words:
                raw_eng, mode_tag = translate_gloss_hybrid(sentence_words)
                translated_sentence = emotion_tracker.modulate_sentence(raw_eng)
                prosody = emotion_tracker.get_prosody()
                print(f"[{mode_tag} | {emotion_tracker.current_emotion}] {translated_sentence}")
                speak_text_async(translated_sentence, prosody["win_rate"])
            elif key == 8 and sentence_words:
                sentence_words.pop()
                translated_sentence = ""
            elif key == ord("c"):
                sentence_words.clear()
                translated_sentence = ""

    emotion_tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
