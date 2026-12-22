# Changelog

All notable changes to **MeiKural** are documented here.

## [1.1.0] — 2026-12-22
### Added
- Confidence and Top-1/Top-2 margin gate (`prediction_gate.py`) shared across live WebRTC, Tab 2 video upload, and desktop OpenCV (`realtime_prediction.py`).
- Offline Tamil (`ta-IN`) and Hindi (`hi-IN`) SOV grammar adapters (`language_adapters.py`) covering all 27 V4 ISL classes.
- Sidebar output language selector (`English` / `தமிழ்` / `हिन्दी`) with BCP-47 browser TTS routing and localized word auto-speak in `app.py`.
- Gate calibration script (`experiments/calibrate_gate.py`) and unit tests (`tests/test_prediction_gate.py`, `tests/test_language_adapters.py`).

### Changed
- Calibrated default gate cutoffs on the V4 validation split from `0.45 / 0.15` to `0.25 / 0.15` (val: 38/54, 70.4% coverage, 92.1% selective accuracy, 5/8 errors caught; test: 55/81, 67.9% coverage, 94.5% selective accuracy, 6/9 errors caught).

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
