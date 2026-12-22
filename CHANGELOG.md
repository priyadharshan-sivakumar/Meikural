# Changelog

All notable changes to **MeiKural** are documented here.

## [1.0.0] — 2026-12-22
### Added
- Frozen 27-class ISL ExtraTrees V4 baseline (`models/signova_et_v4.pkl`: 87.04% val, 88.89% test, 88.24% Macro-F1 on 81 test clips).
- Dual-branch MediaPipe HandLandmarker and FaceLandmarker pipeline with `MeiEmotionTracker` prosody modulation (`?`, `!`, `.`).
- Offline-first hybrid ISL-to-English grammar engine (`isl_translator.py`) with optional `gemini-3.5-flash-lite` refinement and automatic offline fallback.
- Browser WebRTC / video upload interface (`app.py`) and optional Windows OpenCV desktop loop (`realtime_prediction.py`).
- MIT `LICENSE`, 8 experiment visualizations under `Visualizations/`, and project deck under `docs/meikural_documentation.pdf`.
- Engineering baseline: `pyproject.toml`, `requirements-dev.txt`, `.streamlit/secrets.toml.example`, `models/MODEL_CARD.md`, `tests/`, and GitHub Actions CI.

### Fixed
- Aligned `requirements.txt` pins with the working local `.venv` (`scikit-learn==1.10.0`, `numpy==2.5.5`, `joblib==1.6.0`, `mediapipe==1.3.0`, `streamlit==1.68.0`).
- Rejected CLAHE preprocessing after observing a -2.99 pp hand-detection drop (38/67 vs. 36/67 frames).
