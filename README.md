<p align="center">
  <img src="assets/meikural_logo.png" alt="MeiKural Logo" width="220" />
</p>

# MeiKural

**Real-Time Indian Sign Language (ISL) to English & Expression-Aware Voice Translator**

**MeiKural** (*Mei* = gesture and facial expression; *Kural* = voice) captures live ISL word signs and facial cues from a webcam or video, converts raw gloss sequences into grammatical English sentences, and speaks them aloud with expression-adjusted tone.

---

## Project Information

**Project Title:**  
MeiKural — Real-Time Indian Sign Language (ISL) to English & Expression-Aware Voice Translator

**Industry Name:**  
Assistive Technology & Artificial Intelligence (Accessibility & Inclusive Communication)

**Problem Statement:**  
Daily communication between Deaf ISL signers and non-signers is constrained by limited interpreter availability. Basic gesture classifiers also miss facial prosody (questions vs. exclamations), output raw ungrammatical gloss words instead of natural English sentences, and operate as closed-set models that can misclassify unfamiliar or out-of-vocabulary signs.

**Proposed Solution / Analysis Questions:**  
MeiKural pairs a dual-branch computer vision pipeline (MediaPipe hand + face tracking), a canonical 3D hand-shape `ExtraTreesClassifier` (V4), expression-aware prosody modulation, and a hybrid offline-first ISL-to-English grammar engine (with optional `gemini-3.5-flash-lite` refinement). The analysis addresses:
1. How accurately does the V4 model classify 27 isolated ISL word signs on held-out test clips?
2. Which visually similar sign pairs (e.g., `father` vs. `mother`) cause confusion without fine-grained finger geometry?
3. How do low-light preprocessing methods (CLAHE and gamma correction) affect landmark detection reliability?
4. What confidence threshold and Top-1 vs. Top-2 margin separate known signs from unfamiliar gestures?
5. How can gloss-level output stay decoupled from target language rules for future Tamil and Hindi expansion?

**Dataset Name:**  
`isl_isolated_40words` (27 active ISL word classes trained in V4; 81 held-out test clips)

**Dataset Source:**  
Public ISL isolated word video dataset fetched via `training/download_dataset.py` — *[replace with the exact source URL/credit before final submission]*

**Tools & Technologies:**
- Python (`.venv`)
- NumPy (`2.5.5`)
- Scikit-learn (`1.10.0`) — `ExtraTreesClassifier`
- Joblib (`1.6.0`) — model serialization (`models/signova_et_v4.pkl`, 55.49 MB)
- MediaPipe (`1.3.0`) — HandLandmarker & FaceLandmarker
- OpenCV (`cv2`) — video capture, CLAHE & gamma preprocessing, desktop loop
- Streamlit (`1.68.0`), `streamlit-webrtc` (`0.79.1`), & PyAV (`19.1.0`) — browser UI & webcam streaming
- Google GenAI SDK (`google-genai==3.11.1`) — optional `gemini-3.5-flash-lite` refinement
- Git & GitHub — version control and documentation
- *[Keep/add Jupyter Notebook, Pandas, Matplotlib, or Seaborn here only if used in your local analysis]*

---

## Project Workflow

**Industry Selection → Problem Identification → Dataset Collection → Data Cleaning → Data Transformation → Data Analysis → Data Visualization → Insights → Recommendations**

---

## Features

- **Live Hand & Face Tracking:** MediaPipe HandLandmarker (21 3D landmarks per hand) and FaceLandmarker blendshapes.
- **3D Hand-Shape Classifier (V4):** Canonical palm-normalized coordinates, velocity, fingertip extensions, thumb-pinch distances, and curl ratios powered by `ExtraTreesClassifier` (5,940 features; ~88.89% test accuracy, ~88.24% Macro-F1 across 27 ISL classes on 81 test clips).
- **Hybrid ISL-to-English Grammar (`isl_translator.py`):** Offline SOV-to-SVO rule engine (~1 ms) with optional `gemini-3.5-flash-lite` refinement and automatic offline fallback.
- **Expression-Aware Voice (`emotion_tracker.py`):** Adjusts sentence punctuation (`?`, `!`, `.`), pitch, and speaking rate based on detected facial expression.
- **Two Modes:** Browser WebRTC app (`app.py`, live webcam and recorded video upload) and optional Windows desktop OpenCV mode (`realtime_prediction.py`).

---

## Data Analysis & Visualization

Based on the scripts in `training/` and `experiments/`, the project performs the following actual analyses:

- **Comparison / Benchmark Analysis (`experiments/benchmark_experiments.py`, `experiments/test_v3_robustness.py`):** Compares V4 performance (accuracy and Macro-F1 across 27 ISL classes) against earlier iterations and robustness checks.
- **Error & Confusion Analysis (`experiments/analyze_errors.py`):** Inspects misclassifications on held-out test clips to identify confused sign pairs.
- **Feature / Hand-Shape Separation Analysis (`experiments/test_v4_handshape.py`):** Evaluates canonical 3D finger-geometry features (`(30, 128)` → `(1, 5940)`) targeting close hand-shape pairs such as `father` and `mother`.
- **Time-Based / Landmark Movement Analysis (`experiments/plot_landmark_movement.py`):** Plots 30-frame landmark motion trajectories across gesture sequences.
- **Low-Light Detection Comparison (`experiments/test_clahe_detection.py`, `experiments/test_gamma_detection.py`):** Compares CLAHE contrast enhancement and gamma correction for landmark detection under poor lighting.

---

## Key Insights

- **Strong 27-Class V4 Baseline:** The `ExtraTreesClassifier` V4 model achieves **~88.89% test accuracy** and **~88.24% Macro-F1** across 27 ISL classes on 81 held-out test clips.
- **Canonical 3D Hand-Shape Features Matter:** Transforming raw 30-frame sequences `(30, 128)` into palm-normalized, scale-invariant, handedness-aware 5,940-feature vectors helps separate near-identical hand shapes such as `father` and `mother`.
- **Closed-Set Vulnerability:** Because `ExtraTreesClassifier.predict_proba()` forces probabilities across the 27 trained classes to sum to `1.0`, the low `MIN_SENTENCE_CONFIDENCE = 0.25` cutoff in `app.py` lets unfamiliar or untrained signs slip through as false word predictions.
- **Strict Environment Reproducibility:** Loading `models/signova_et_v4.pkl` requires `scikit-learn==1.10.0`; loading it with older versions (e.g., `1.8.0`) raises a `Tree.__cinit__` `TypeError`.
- **SOV Word-Order Advantage:** Keeping vision output as ISL gloss tokens cleanly decouples sign recognition from output language grammar, aligning naturally with SOV Indian languages (such as Tamil and Hindi).

---

## Recommendations

- **Add a Confidence + Margin Gate (Immediate):** Raise `MIN_SENTENCE_CONFIDENCE` (starting value `0.45`) and enforce a Top-1 vs. Top-2 margin (starting value `0.15`) in `app.py`, calibrated against real test and untrained clips, so unfamiliar signs show as `Unknown / Not in vocab` instead of being spoken wrongly.
- **Train an Explicit `UNKNOWN` Class (V5):** Collect 30–50 varied non-target/out-of-vocabulary clips alongside expanding the vocabulary from 27 toward 40+ ISL words.
- **Lock Dependencies & Plan Model Hosting:** Keep `requirements.txt` aligned with the tested `.venv` (`scikit-learn==1.10.0`), and move `models/signova_et_v4.pkl` (currently 55.49 MB) to **GitHub Releases** before future versions approach GitHub's 100 MB file limit.
- **Expand Multilingually Without Retraining Vision:** Plug in Tamil and Hindi translation/TTS adapters downstream of the gloss + emotion layer rather than retraining the gesture classifier per language.

---

## Visualization Screenshots

> Upload your actual generated charts or notebook screenshots into a `Visualizations/` folder in this repository, then replace the placeholder heading and filename below with each real file.

### [Visualization Name]

![Visualization](Visualizations/visualization1.png)

---

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(If PowerShell ever resolves `python` outside `.venv`, launch directly with `.\.venv\Scripts\python.exe -m streamlit run app.py`.)*

Optional desktop OpenCV mode:

```powershell
python realtime_prediction.py
```

## Optional: Gemini Cloud Grammar Refinement

Create `.streamlit/secrets.toml` locally (**do not commit this file to GitHub**):

```toml
GEMINI_API_KEY = "your-api-key"
```
