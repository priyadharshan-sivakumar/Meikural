<p align="center">
  <img src="assets/meikural new logo.png" alt="MeiKural Logo" width="220" />
</p>

# MeiKural

**Real-Time Indian Sign Language (ISL) to English & Expression-Aware Voice Translator**

**MeiKural** (*Mei* = gesture and facial expression; *Kural* = voice) captures live ISL word signs and facial cues from a webcam or video, converts raw gloss sequences into grammatical English sentences, and speaks them aloud with expression-adjusted tone.

## Features
- **Live Hand & Face Tracking:** MediaPipe HandLandmarker (21 3D landmarks per hand) and FaceLandmarker blendshapes.
- **3D Hand-Shape Classifier (V4):** Canonical palm-normalized coordinates, velocity, fingertip extensions, thumb-pinch distances, and curl ratios powered by ExtraTreesClassifier (5,940 features; ~88.89% test accuracy, ~88.24% Macro-F1 across 27 ISL classes on 81 test clips).
- **Hybrid ISL-to-English Grammar (`isl_translator.py`):** Offline SOV-to-SVO rule engine (~1 ms) with optional `gemini-3.5-flash-lite` refinement and automatic offline fallback.
- **Expression-Aware Voice (`emotion_tracker.py`):** Adjusts sentence punctuation (`?`, `!`, `.`), pitch, and speaking rate based on detected facial expression.
- **Two Modes:** Browser WebRTC app (`app.py`) and optional Windows desktop OpenCV mode (`realtime_prediction.py`).

## Quick Start (Windows)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    streamlit run app.py

Optional desktop OpenCV mode:

    python realtime_prediction.py

## Optional: Gemini Cloud Grammar Refinement
Create `.streamlit/secrets.toml` locally (do not commit this file to GitHub):

    GEMINI_API_KEY = "your-api-key"
