import urllib.request
from collections import deque
from pathlib import Path
import mediapipe as mp

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def ensure_face_landmarker_model(model_path: Path) -> bool:
    """Downloads MediaPipe FaceLandmarker task file once if missing locally."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return True
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading face_landmarker.task to {model_path}...")
        urllib.request.urlretrieve(FACE_MODEL_URL, str(model_path))
        return model_path.exists() and model_path.stat().st_size > 100_000
    except Exception as err:
        print(f"[MeiEmotionTracker] Offline fallback (Neutral mode): {err}")
        return False


class MeiEmotionTracker:
    """
    Tracks facial blendshapes via MediaPipe FaceLandmarker to detect
    non-manual ISL markers (eyebrow-raise questions, warmth, urgency)
    and modulate English punctuation and spoken prosody.
    """

    PROSODY_MAP = {
        "Neutral": {"pitch": 1.00, "rate": 0.95, "win_rate": 0, "punct": "."},
        "Questioning": {"pitch": 1.14, "rate": 0.95, "win_rate": 0, "punct": "?"},
        "Happy / Warm": {"pitch": 1.10, "rate": 1.02, "win_rate": 1, "punct": "!"},
        "Urgent / Serious": {"pitch": 0.90, "rate": 1.08, "win_rate": 2, "punct": "!"},
    }

    def __init__(self, model_path: Path, history_size: int = 12):
        self.enabled = False
        self.landmarker = None
        self.history = deque(maxlen=history_size)
        self.current_emotion = "Neutral"
        self.confidence = 0.0

        if ensure_face_landmarker_model(Path(model_path)):
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.VIDEO,
                output_face_blendshapes=True,
                num_faces=1,
            )
            self.landmarker = FaceLandmarker.create_from_options(options)
            self.enabled = True

    def update(self, mp_image, timestamp_ms: int):
        if not self.enabled or self.landmarker is None:
            return self.current_emotion, self.confidence

        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_blendshapes:
            return self.current_emotion, self.confidence

        scores = {
            cat.category_name: cat.score
            for cat in result.face_blendshapes[0]
        }

        smile = 0.5 * (
            scores.get("mouthSmileLeft", 0.0) + scores.get("mouthSmileRight", 0.0)
        )
        brow_up = (
            0.5 * scores.get("browInnerUp", 0.0)
            + 0.25 * scores.get("browOuterUpLeft", 0.0)
            + 0.25 * scores.get("browOuterUpRight", 0.0)
        )
        brow_down = 0.5 * (
            scores.get("browDownLeft", 0.0) + scores.get("browDownRight", 0.0)
        )
        eye_wide = 0.5 * (
            scores.get("eyeWideLeft", 0.0) + scores.get("eyeWideRight", 0.0)
        )

        candidates = {
            "Happy / Warm": smile,
            "Questioning": 0.7 * brow_up + 0.3 * eye_wide,
            "Urgent / Serious": brow_down,
        }
        best_label, best_score = max(candidates.items(), key=lambda kv: kv[1])

        if best_score < 0.36:
            best_label = "Neutral"
            best_score = 1.0 - best_score

        self.history.append((best_label, best_score))

        counts = {}
        for lbl, sc in self.history:
            counts[lbl] = counts.get(lbl, 0.0) + sc
        self.current_emotion = max(counts.items(), key=lambda kv: kv[1])[0]
        self.confidence = min(1.0, best_score)
        return self.current_emotion, self.confidence

    def modulate_sentence(self, sentence: str, emotion: str = None) -> str:
        text = (sentence or "").strip()
        if not text:
            return text
        emo = emotion or self.current_emotion
        target_punct = self.PROSODY_MAP.get(emo, self.PROSODY_MAP["Neutral"])["punct"]

        if text.endswith((".", "!", "?")):
            if text.endswith("?") and target_punct == ".":
                return text
            return text[:-1] + target_punct
        return text + target_punct

    def get_prosody(self, emotion: str = None) -> dict:
        emo = emotion or self.current_emotion
        return self.PROSODY_MAP.get(emo, self.PROSODY_MAP["Neutral"])

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()


if __name__ == "__main__":
    tracker = MeiEmotionTracker(Path("models/face_landmarker.task"))
    print("FaceLandmarker ready:", tracker.enabled)
    tracker.close()
