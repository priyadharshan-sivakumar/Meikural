import os
import json
import time
import tempfile
import threading
from pathlib import Path

import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase

from signova_features import transform_sequences
from isl_translator import translate_gloss_hybrid
from emotion_tracker import MeiEmotionTracker
from language_adapters import HINDI_LEXICON, SUPPORTED_LANGUAGES, TAMIL_LEXICON, translate_gloss_multilingual
from prediction_gate import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN,
    UNKNOWN_LABEL,
    gate_predictions,
)

# -----------------------------------------
# PATHS & PAGE CONFIG
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "meikural_logo.png"
MODEL_PATH = BASE_DIR / "models" / "signova_et_v4.pkl"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
FACE_MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
RAW_DATASET_DIR = BASE_DIR / "data" / "raw" / "isl_isolated_40words"

PAGE_ICON = str(LOGO_PATH) if LOGO_PATH.exists() else ":material/record_voice_over:"

st.set_page_config(
    page_title="MeiKural — Real-Time ISL to English & Voice Translator",
    page_icon=PAGE_ICON,
    layout="wide",
)

if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH))

try:
    if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

# -----------------------------------------
# MODEL & TRACKING CONSTANTS
# -----------------------------------------

SEQUENCE_LENGTH = 30
from prediction_gate import (
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_MARGIN,
    UNKNOWN_LABEL,
    gate_predictions,
)

MIN_GESTURE_FRAMES = 8
MAX_GESTURE_FRAMES = 90
END_NO_HAND_FRAMES = 8
MIN_SENTENCE_CONFIDENCE = DEFAULT_MIN_CONFIDENCE
MIN_TOP2_MARGIN = DEFAULT_MIN_MARGIN

FOREHEAD_LINE_RATIO = 0.32
CHEEK_LINE_RATIO = 0.52
BOTTOM_TRIM_Y = 0.82

RTC_CONFIGURATION = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}
    ]
}


# -----------------------------------------
# CACHED MODEL & FEATURE HELPERS
# -----------------------------------------

@st.cache_resource
def load_meikural_model():
    artifact = joblib.load(MODEL_PATH)
    return (
        artifact["model"],
        list(artifact["classes"]),
        artifact.get("feature_version", "canonical_handshape_v4"),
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


def run_v4_inference(gesture_frames, model, classes):
    trimmed = trim_entry_exit_frames(gesture_frames)
    indices = np.linspace(0, len(trimmed) - 1, SEQUENCE_LENGTH).round().astype(int)
    seq_array = np.array([trimmed[i] for i in indices], dtype=np.float32)

    features = transform_sequences(seq_array)
    probs = model.predict_proba(features)[0]
    top5_idx = np.argsort(probs)[::-1][:5]

    predictions = [
        {"label": str(classes[i]), "confidence": float(probs[i])}
        for i in top5_idx
    ]
    return predictions, len(trimmed)


# -----------------------------------------
# LIVE WEBRTC VIDEO PROCESSOR
# -----------------------------------------

class MeikuralVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.classes, _ = load_meikural_model()
        self.lock = threading.Lock()

        self.gesture_frames = []
        self.no_hand_streak = 0
        self.last_ts = 0
        self.frame_counter = 0

        self.last_prediction = "None yet"
        self.last_confidence = 0.0
        self.top3_predictions = []
        self.sentence_words = []

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.emotion_tracker = MeiEmotionTracker(FACE_MODEL_PATH)

    def _finalize_clip(self):
        if len(self.gesture_frames) < MIN_GESTURE_FRAMES:
            self.gesture_frames.clear()
            return

        preds, _ = run_v4_inference(self.gesture_frames, self.model, self.classes)
        self.gesture_frames.clear()

        decision = gate_predictions(
            preds,
            min_conf=MIN_SENTENCE_CONFIDENCE,
            min_margin=MIN_TOP2_MARGIN,
        )
        with self.lock:
            self.last_confidence = decision.confidence
            self.top3_predictions = preds[:3]
            if decision.accepted:
                self.last_prediction = decision.label
                self.sentence_words.append(decision.label)
            else:
                self.last_prediction = UNKNOWN_LABEL

    def pop_word(self):
        with self.lock:
            if self.sentence_words:
                self.sentence_words.pop()

    def clear_words(self):
        with self.lock:
            self.sentence_words.clear()

    def add_word(self, word: str):
        with self.lock:
            if word:
                self.sentence_words.append(word)

    def get_state(self):
        with self.lock:
            return {
                "last_prediction": self.last_prediction,
                "last_confidence": self.last_confidence,
                "top3": list(self.top3_predictions),
                "sentence_words": list(self.sentence_words),
                "recording_frames": len(self.gesture_frames),
                "emotion": self.emotion_tracker.current_emotion,
                "emotion_conf": self.emotion_tracker.confidence,
                "face_enabled": self.emotion_tracker.enabled,
            }

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape

        target_w = 320
        target_h = max(180, int(h * (target_w / max(w, 1))))
        small_bgr = cv2.resize(img, (target_w, target_h))
        rgb_frame = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.last_ts = max(self.last_ts + 1, int(time.monotonic() * 1000))
        self.frame_counter += 1

        if self.emotion_tracker.enabled and (self.frame_counter % 2 == 0):
            self.emotion_tracker.update(mp_image, self.last_ts)

        result = self.landmarker.detect_for_video(mp_image, self.last_ts)
        features = extract_features(result)
        hand_detected = (features[0] > 0.5) or (features[1] > 0.5)

        if hand_detected:
            self.no_hand_streak = 0
            self.gesture_frames.append(features)
            if len(self.gesture_frames) >= MAX_GESTURE_FRAMES:
                self._finalize_clip()
        else:
            if len(self.gesture_frames) > 0:
                self.no_hand_streak += 1
                if self.no_hand_streak >= END_NO_HAND_FRAMES:
                    self._finalize_clip()
                    self.no_hand_streak = 0

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(img, (cx, cy), 4, (212, 245, 0), -1)

        display = cv2.flip(img, 1)

        # Forehead & cheek framing guides
        forehead_y = int(h * FOREHEAD_LINE_RATIO)
        cheek_y = int(h * CHEEK_LINE_RATIO)
        cv2.line(display, (0, forehead_y), (w, forehead_y), (110, 110, 110), 1)
        cv2.line(display, (0, cheek_y), (w, cheek_y), (110, 110, 110), 1)
        cv2.putText(
            display,
            "Forehead",
            (w - 95, max(16, forehead_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
        )
        cv2.putText(
            display,
            "Cheek / Chin",
            (w - 115, max(16, cheek_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
        )

        # Top HUD overlay
        state = self.get_state()
        cv2.rectangle(display, (0, 0), (w, 68), (18, 18, 24), -1)
        pred_label = (
            f"MeiKural Sign: {state['last_prediction']} ({state['last_confidence']*100:.0f}%)"
            if state["last_confidence"] > 0
            else f"MeiKural Sign: {state['last_prediction']}"
        )
        rec_frames = state["recording_frames"]
        status_txt = (
            f"RECORDING ({rec_frames}f) | Mei: {state['emotion']}"
            if rec_frames > 0
            else f"READY | Mei: {state['emotion']}"
        )
        status_col = (74, 110, 255) if rec_frames > 0 else (255, 107, 126)

        cv2.putText(
            display,
            pred_label,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (248, 250, 252),
            2,
        )
        cv2.putText(
            display,
            status_txt,
            (12, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            status_col,
            1,
        )

        return av.VideoFrame.from_ndarray(display, format="bgr24")


# -----------------------------------------
# VIDEO FILE INFERENCE & ENGLISH BROWSER TTS
# -----------------------------------------

def predict_video_clip(video_path: str, model, classes):
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open the selected video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    gesture_frames = []
    total_frames = 0
    prev_ts = -1

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                total_frames += 1
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                ts_ms = max(prev_ts + 1, int((total_frames / fps) * 1000))
                prev_ts = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)
                feat = extract_features(result)
                if (feat[0] > 0.5) or (feat[1] > 0.5):
                    gesture_frames.append(feat)
    finally:
        cap.release()

    if len(gesture_frames) < MIN_GESTURE_FRAMES:
        return None, {
            "total_frames": total_frames,
            "detected_frames": len(gesture_frames),
            "trimmed_frames": 0,
        }

    preds, trimmed_len = run_v4_inference(gesture_frames, model, classes)
    return preds, {
        "total_frames": total_frames,
        "detected_frames": len(gesture_frames),
        "trimmed_frames": trimmed_len,
    }


def render_browser_tts(
    text: str,
    pitch: float = 1.0,
    rate: float = 0.95,
    lang: str = "en-IN",
):
    safe_text = json.dumps(text)
    safe_lang = json.dumps(lang)
    components.html(
        f"""
        <script>
            window.speechSynthesis.cancel();
            const utterance = new SpeechSynthesisUtterance({safe_text});
            const targetLang = {safe_lang};
            utterance.lang = targetLang;
            utterance.pitch = {pitch};
            utterance.rate = {rate};
            const voices = window.speechSynthesis.getVoices();
            const match =
                voices.find((v) => v.lang === targetLang) ||
                voices.find((v) =>
                    v.lang.toLowerCase().startsWith(targetLang.slice(0, 2).toLowerCase())
                );
            if (match) utterance.voice = match;
            window.speechSynthesis.speak(utterance);
        </script>
        """,
        height=0,
    )


def _emotion_punctuation(emotion: str, enabled: bool) -> str:
    if not enabled:
        return "."
    helper = MeiEmotionTracker.__new__(MeiEmotionTracker)
    helper.current_emotion = emotion
    probe = helper.modulate_sentence("ok.", emotion).strip()
    if probe and probe[-1] in ("?", "!", "."):
        return probe[-1]
    return "."


# -----------------------------------------
# SESSION STATE & HEADER UI
# -----------------------------------------

if "manual_words" not in st.session_state:
    st.session_state.manual_words = []
if "last_spoken_len" not in st.session_state:
    st.session_state.last_spoken_len = 0
if "upload_predictions" not in st.session_state:
    st.session_state.upload_predictions = None

col_logo, col_header = st.columns([0.11, 0.89], vertical_alignment="center")
with col_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=92)
with col_header:
    st.title("MeiKural — Real-Time ISL to English & Voice Translator")
    st.caption(
        "Translating Gestures and Expressions into Grammatical English & Spoken Voice • "
        "WebRTC + MediaPipe + 3D Hand-Shape ExtraTrees (V4)"
    )

if not MODEL_PATH.exists() or not HAND_MODEL_PATH.exists():
    st.error("Missing `models/signova_et_v4.pkl` or `models/hand_landmarker.task`.")
    st.stop()

model, classes, feat_version = load_meikural_model()

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=150)
    st.header("MeiKural Controls")
    st.success(f"Engine: `MeiKural V4` ({len(classes)} ISL words)")
    st.info(f"Features: `{feat_version}`")

    use_cloud_llm = st.toggle(
        "Gemini Cloud Grammar Refinement",
        value=True,
        help="Uses Gemini API when GEMINI_API_KEY is configured, with automatic offline ISL rule fallback.",
    )
    use_mei_emotion = st.toggle(
        "Mei Expression Prosody & Punctuation",
        value=True,
        help="Uses FaceLandmarker blendshapes to detect questions and emotional tone for punctuation and voice pitch.",
    )
    auto_speak_words = st.toggle(
        "Auto-Speak Recognized Words",
        value=True,
        help="Speaks each recognized English word as soon as you complete the sign.",
    )
    output_lang = st.selectbox(
        "Output Language (Sentence & TTS)",
        options=list(SUPPORTED_LANGUAGES.keys()),
        format_func=lambda code: (
            f"{SUPPORTED_LANGUAGES[code].name} ({SUPPORTED_LANGUAGES[code].native_name})"
        ),
        index=0,
        help="English uses offline SOV-to-SVO + optional Gemini; Tamil & Hindi use offline SOV adapters.",
    )
    lang_spec = SUPPORTED_LANGUAGES[output_lang]
    if output_lang != "en":
        st.caption(
            f"Offline SOV adapter active (`{lang_spec.bcp47}`). "
            "If voice output is silent, install the matching OS/Edge language voice pack."
        )

tab_live, tab_upload, tab_arch = st.tabs([
    ":material/videocam: Live Webcam Tracking",
    ":material/movie: Video Clip Inference",
    ":material/graphic_eq: Architecture & Benchmarks",
])

# -----------------------------------------
# TAB 1: LIVE WEBRTC WEBCAM TRACKING
# -----------------------------------------
with tab_live:
    col_cam, col_panel = st.columns([1.25, 1.0], gap="large")

    with col_cam:
        st.subheader("Live Camera Feed")
        st.caption(
            "Click **START** and allow camera access. Raise your hand to sign, then lower your hand out of frame to trigger recognition."
        )
        ctx = webrtc_streamer(
            key="meikural-live-webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=MeikuralVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    with col_panel:
        st.subheader("Live English Sentence & Voice Output")

        @st.fragment(run_every=1)
        def live_translation_panel():
            processor = ctx.video_processor
            emotion = "Neutral"
            prosody = {"pitch": 1.0, "rate": 0.95, "punct": "."}

            if processor is not None:
                state = processor.get_state()
                words = state["sentence_words"]
                emotion = state["emotion"] if use_mei_emotion else "Neutral"
                prosody = MeiEmotionTracker.PROSODY_MAP.get(emotion, prosody)

                if state["face_enabled"] and use_mei_emotion:
                    st.caption(
                        f"**Detected Mei Expression:** `{emotion}` ({state['emotion_conf']*100:.0f}%) • "
                        f"Pitch `{prosody['pitch']}x` | Rate `{prosody['rate']}x`"
                    )

                if state["top3"]:
                    st.markdown("**Latest Sign Confidence:**")
                    for item in state["top3"]:
                        st.progress(
                            min(max(item["confidence"], 0.0), 1.0),
                            text=f"{item['label']} — {item['confidence']*100:.1f}%",
                        )

                if auto_speak_words and len(words) > st.session_state.last_spoken_len:
                    spoken_word = words[-1]
                    if output_lang == "ta":
                        spoken_word = TAMIL_LEXICON.get(spoken_word.lower(), spoken_word)
                    elif output_lang == "hi":
                        spoken_word = HINDI_LEXICON.get(spoken_word.lower(), spoken_word)
                    render_browser_tts(
                        spoken_word,
                        prosody["pitch"],
                        prosody["rate"],
                        lang=lang_spec.bcp47,
                    )
                st.session_state.last_spoken_len = len(words)
            else:
                words = st.session_state.manual_words
                st.info("Click **START** on the webcam feed to begin live MeiKural tracking.")

            c1, c2 = st.columns(2)
            with c1:
                if st.button("Undo Last Word", icon=":material/undo:", use_container_width=True):
                    if processor is not None:
                        processor.pop_word()
                    elif st.session_state.manual_words:
                        st.session_state.manual_words.pop()
                    st.rerun()
            with c2:
                if st.button("Clear Sentence", icon=":material/delete:", use_container_width=True):
                    if processor is not None:
                        processor.clear_words()
                    st.session_state.manual_words.clear()
                    st.session_state.last_spoken_len = 0
                    st.rerun()

            st.markdown("**Chained ISL Gloss Sequence (SOV Order):**")
            if words:
                st.code("  →  ".join(words))
                if output_lang == "en":
                    raw_text, mode_tag = translate_gloss_hybrid(words, use_cloud=use_cloud_llm)
                    helper = MeiEmotionTracker.__new__(MeiEmotionTracker)
                    helper.current_emotion = emotion
                    final_text = (
                        helper.modulate_sentence(raw_text, emotion) if use_mei_emotion else raw_text
                    )
                else:
                    punct = _emotion_punctuation(emotion, use_mei_emotion)
                    adapted = translate_gloss_multilingual(words, lang=output_lang, punctuation=punct)
                    final_text, mode_tag = adapted.text, adapted.mode

                st.markdown(f"**Smoothed {lang_spec.name} Sentence** (`{mode_tag}` | `{emotion}`):")
                st.success(f"### {final_text}")

                if st.button(
                    f"Speak Full {lang_spec.name} Sentence",
                    icon=":material/volume_up:",
                    type="primary",
                    use_container_width=True,
                ):
                    render_browser_tts(
                        final_text,
                        prosody["pitch"],
                        prosody["rate"],
                        lang=lang_spec.bcp47,
                    )
            else:
                st.caption("No words chained yet. Perform a sign on camera to start building a sentence.")

        live_translation_panel()

# -----------------------------------------
# TAB 2: VIDEO UPLOAD / SAMPLE INFERENCE
# -----------------------------------------
with tab_upload:
    col_v, col_s = st.columns([1.15, 1.0], gap="large")

    with col_v:
        st.subheader("Analyze Recorded Video")
        source_mode = st.radio(
            "Source",
            ["Upload Video (.mp4 / .avi / .mov)", "Local ISL500 Sample"],
            horizontal=True,
        )

        selected_video_path = None
        temp_file = None

        if source_mode == "Upload Video (.mp4 / .avi / .mov)":
            uploaded = st.file_uploader("Upload signing video", type=["mp4", "avi", "mov"])
            if uploaded is not None:
                suffix = Path(uploaded.name).suffix or ".mp4"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(uploaded.read())
                tmp.close()
                selected_video_path = tmp.name
                temp_file = tmp.name
        else:
            if RAW_DATASET_DIR.exists():
                cls_choice = st.selectbox("Select Class", sorted(classes))
                clips = sorted((RAW_DATASET_DIR / cls_choice).glob("*.mp4"))
                if clips:
                    chosen = st.selectbox("Select Clip", clips, format_func=lambda p: p.name)
                    selected_video_path = str(chosen)
            else:
                st.info("Local dataset folder is omitted in cloud deployment—use Upload Video above.")

        if selected_video_path:
            st.video(selected_video_path)
            if st.button(
                "Recognize Video Sign",
                icon=":material/search:",
                type="primary",
                use_container_width=True,
            ):
                with st.spinner("Running MediaPipe + MeiKural V4 classification..."):
                    try:
                        preds, _ = predict_video_clip(selected_video_path, model, classes)
                        st.session_state.upload_predictions = preds
                    finally:
                        if temp_file and os.path.exists(temp_file):
                            os.unlink(temp_file)

        if st.session_state.upload_predictions:
            preds = st.session_state.upload_predictions
            decision = gate_predictions(
                preds,
                min_conf=MIN_SENTENCE_CONFIDENCE,
                min_margin=MIN_TOP2_MARGIN,
            )
            if decision.accepted:
                st.success(
                    f"**Top Prediction:** `{decision.label}` "
                    f"({decision.confidence*100:.1f}%, margin {decision.margin*100:.1f}%)"
                )
            else:
                st.warning(
                    f"**{UNKNOWN_LABEL}** "
                    f"(top guess `{preds[0]['label']}` at {decision.confidence*100:.1f}%, "
                    f"margin {decision.margin*100:.1f}%, reason: `{decision.reason}`)"
                )
            for item in preds[:3]:
                st.progress(
                    min(max(item["confidence"], 0.0), 1.0),
                    text=f"{item['label']} — {item['confidence']*100:.1f}%",
                )
            if decision.accepted and st.button(
                f"Add '{decision.label}' to Sentence",
                icon=":material/add:",
                use_container_width=True,
            ):
                if ctx.video_processor is not None:
                    ctx.video_processor.add_word(decision.label)
                else:
                    st.session_state.manual_words.append(decision.label)
                st.rerun()

    with col_s:
        st.subheader("Offline ISL Gloss Sandbox")
        picked = st.selectbox("Add vocabulary word manually:", [""] + sorted(classes))
        if st.button("Add Word", icon=":material/add:") and picked:
            st.session_state.manual_words.append(picked)
            st.rerun()

        if st.session_state.manual_words:
            st.code("  →  ".join(st.session_state.manual_words))
            if output_lang == "en":
                sandbox_text, tag = translate_gloss_hybrid(
                    st.session_state.manual_words, use_cloud=use_cloud_llm
                )
            else:
                adapted = translate_gloss_multilingual(
                    st.session_state.manual_words, lang=output_lang
                )
                sandbox_text, tag = adapted.text, adapted.mode
            st.info(f"**[{tag}]** {sandbox_text}")
            if st.button(f"Speak Sandbox {lang_spec.name} Sentence", icon=":material/volume_up:"):
                render_browser_tts(sandbox_text, lang=lang_spec.bcp47)

# -----------------------------------------
# TAB 3: ARCHITECTURE & BENCHMARKS
# -----------------------------------------
with tab_arch:
    st.subheader("MeiKural V4 Performance & System Design")
    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy (81 clips)", "88.89%")
    m2.metric("Validation Accuracy", "87.04%")
    m3.metric("Test Macro-F1", "88.24%")

    st.markdown(
        """
        - **Browser-Native Live Capture:** `streamlit-webrtc` streams client camera frames over WebRTC with public STUN negotiation so live webcam tracking works both locally and in cloud deployments.
        - **3D Hand-Shape Geometry (V4):** Combines palm-normalized coordinates, wrist-centered trajectory normalization, fingertip extensions, thumb-pinch distances, finger spread, and curl ratios.
        - **Non-Manual Expression Tracking (`Mei`):** MediaPipe `FaceLandmarker` blendshapes detect eyebrow raises and facial tone to modulate English sentence punctuation and spoken prosody (`Kural`).
        - **Hybrid Edge-to-Cloud Grammar:** Deterministic ISL SOV-to-English rules run in ~1 ms offline, with optional `gemini-3.5-flash-lite` refinement and automatic timeout fallback.
        """
    )
    st.markdown(f"**27-Word Vocabulary:** `{', '.join(sorted(classes))}`")

