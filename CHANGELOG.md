# Changelog

All notable changes to **MeiKural** are documented here.

## [1.2.0] - 2026-12-22

### Added
- 28-class compressed V5 ExtraTrees model (`models/signova_et_v5.pkl`, `6.06 MiB`, `compress=3`) adding `hospital` plus `159` cross-dataset `INCLUDE`/`CISLR` training clips (`max_features=0.1`, `min_samples_leaf=2`, `sample_weight=2.0` on `ISL500`).
- `hospital` support in offline Tamil (`மருத்துவமனை`, dative `மருத்துவமனைக்கு`) and Hindi (`अस्पताल`) SOV grammar adapters (`language_adapters.py`) and updated unit tests (`17` passing).
- Reproducible V5 scripts (`training/build_sequences_v5.py`, `training/train_model_v5.py`) and V5 model card (`models/MODEL_CARD_V5.md`).

### Changed
- Switched `app.py`, `realtime_prediction.py`, and `experiments/calibrate_gate.py` from `signova_et_v4.pkl` to `signova_et_v5.pkl` (frozen V4 artifact retained for baseline reproducibility).
- Retained `prediction_gate.py` defaults (`0.25` confidence / `0.15` margin): on frozen `ISL500` test (`n=81`), raw accuracy rose `88.89% → 91.36%`, Macro-F1 `88.2 → 91.2`, gated selective accuracy `94.5% @ 67.9% → 98.2% @ 70.4%` (`6/7` errors caught), and unseen sparse OOV rejection reached `12/15` (`80.0%`).

### Deferred to V6
- Explicit webcam-recorded `UNKNOWN` class (non-sign/idle clips) and `okay` (parked after 5-seed evaluation showed `-1.98%` indirect drift on `ISL500` test).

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
