<p align="center">
  <img src="assets/meikural_logo.png" alt="MeiKural Logo" width="220" />
</p>

# MeiKural

![CI](https://github.com/priyadharshan-sivakumar/Meikural/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Slide Deck:** [Project Documentation PDF](docs/meikural_documentation.pdf) | **Model Specs:** [V4 Model Card](models/MODEL_CARD.md) | **History:** [Changelog](CHANGELOG.md)

**Real-Time Indian Sign Language (ISL) to English & Expression-Aware Voice Translator**

**MeiKural** (*Mei* = gesture and facial expression; *Kural* = voice) captures live ISL word signs and facial cues from a webcam or video, converts raw gloss sequences into grammatical English sentences, and speaks them aloud with expression-adjusted tone.

---

## Project Information

### Project Title
**MeiKural — Real-Time Indian Sign Language (ISL) to English & Expression-Aware Voice Translator**

### Industry Name
**Assistive Technology & Artificial Intelligence (Accessibility & Inclusive Communication)**

### Problem Statement
Daily communication between Deaf Indian Sign Language (ISL) signers and non-signers is constrained by limited interpreter availability. Basic gesture classifiers typically miss facial prosody (questions vs. exclamations), output raw ungrammatical gloss words instead of natural English sentences, struggle with visually similar hand shapes (such as `father` vs. `mother`), and operate as closed-set models that can misclassify unfamiliar signs.

### Proposed Solution / Analysis Questions
MeiKural combines dual-branch MediaPipe hand and face landmark tracking, a canonical 3D hand-shape `ExtraTreesClassifier` (V4), expression-aware prosody modulation, and an offline-first hybrid ISL-to-English grammar engine (with optional `gemini-3.5-flash-lite` refinement).

The analysis focuses on:

- Hand-detection stability and 3D landmark motion across gesture sequences
- Impact of low-light preprocessing (CLAHE) on MediaPipe hand-detection rate
- Prediction bias and top confused sign pairs in the baseline model
- Performance comparison across 6 feature/model configurations (`Raw`, `Norm+Vel` with RBF SVM, Linear SVM, Logistic Regression, MLP, and ExtraTrees)
- Effect of canonical 3D hand-shape features on hard confused pairs (`she`, `mother`, `father`, `no`, `yes`)
- Handling out-of-vocabulary gestures in a closed-set 28-class classifier (`0.25/0.15` margin gate active; explicit webcam `UNKNOWN` class planned for V6)

### Dataset Name
- `isl_isolated_40words` (27 active ISL word classes trained in V4)

### Dataset Source
Isolated ISL word video clips are downloaded locally via `training/download_dataset.py` and converted to landmark sequences via `training/extract_dataset.py`. *(Add the exact external dataset URL/citation here if required before final submission.)*

### Dataset & Evaluation Structure
- **Active classes (V4):** **27 ISL word classes**
- **Held-out test set:** **81 clips** (**3 test clips per class**)
- **Raw landmark window:** **`(30, 128)`** per clip (30-frame sequence)
- **Engineered feature vectors:**
  - `Norm+Vel` benchmark pipeline: **4,454 features/video**
  - V4 canonical 3D hand-shape pipeline (`signova_features.py`): **5,940 features/video**

### Target Variable
The target variable is the isolated **ISL word class** across **27 trained classes** (`support = 3` test clips each; **81** test clips total):

| No. | Class | No. | Class | No. | Class |
|---:|---|---:|---|---:|---|
| 1 | `drink` | 10 | `market` | 19 | `tea` |
| 2 | `eat` | 11 | `mother` | 20 | `teacher` |
| 3 | `father` | 12 | `no` | 21 | `thank you` |
| 4 | `food` | 13 | `please` | 22 | `today` |
| 5 | `friend` | 14 | `school` | 23 | `water` |
| 6 | `go` | 15 | `she` | 24 | `what` |
| 7 | `he` | 16 | `sister` | 25 | `where` |
| 8 | `hello` | 17 | `sit` | 26 | `yes` |
| 9 | `help` | 18 | `student` | 27 | `you` |

---

## Core Features

- **Live Hand & Face Tracking:** MediaPipe HandLandmarker (21 3D landmarks per hand) and FaceLandmarker blendshapes.
- **3D Hand-Shape Classifier (V4):** Canonical palm-normalized coordinates, velocity, fingertip extensions, thumb-pinch distances, and curl ratios powered by `ExtraTreesClassifier` (5,940 features; **87.04%** val accuracy, **88.89%** test accuracy, **88.24%** Macro-F1 across 27 ISL classes on 81 test clips).
- **Hybrid ISL-to-English Grammar (`isl_translator.py`):** Offline SOV-to-SVO rule engine (~1 ms) with optional `gemini-3.5-flash-lite` refinement and automatic offline fallback.
- **Expression-Aware Voice (`emotion_tracker.py`):** Adjusts sentence punctuation (`?`, `!`, `.`), pitch, and speaking rate based on detected facial expression.
- **Two Modes:** Browser WebRTC app (`app.py`, live webcam and video upload) and optional Windows desktop OpenCV mode (`realtime_prediction.py`).

---

## Tools & Technologies

- Python (`.venv`)
- NumPy (`2.5.5`)
- Scikit-learn (`1.10.0`) — `ExtraTreesClassifier`, SVM, Logistic Regression, MLP
- Joblib (`1.6.0`) — model serialization (`models/signova_et_v5.pkl`, `6.06 MiB` with `compress=3`; frozen V4 baseline `signova_et_v4.pkl`, `55.49 MB`, retained)
- MediaPipe (`1.3.0`) — HandLandmarker & FaceLandmarker
- OpenCV (`cv2`) — video capture, CLAHE/gamma experiments, desktop loop
- Matplotlib — movement trajectories and preprocessing comparison plots
- Streamlit (`1.68.0`), `streamlit-webrtc` (`0.79.1`), & PyAV (`19.1.0`) — web UI & live streaming
- Google GenAI SDK (`google-genai==3.11.1`) — optional `gemini-3.5-flash-lite` grammar refinement
- Git & GitHub — version control and documentation

---

## Project Workflow

**Industry Selection → Problem Identification → Dataset Collection → Data Cleaning → Data Transformation → Data Analysis → Data Visualization → Insights → Recommendations**

### Workflow Used in the Project

**Video Dataset → MediaPipe Landmark Extraction (`(30, 128)`) → Preprocessing Check (CLAHE) → Train/Val/Test Split → Error & Bias Analysis → Feature Engineering (`4,454` → `5,940` features) → Model Benchmarking & V4 Training → Hybrid Grammar & Prosody Integration → Real-Time App**

---

## Data Cleaning & Feature Engineering

The pipeline in `training/` and `signova_features.py` performs the following verified steps:

- Extracts 21 3D hand landmarks per hand over standardized **30-frame windows** (`(30, 128)`) via `training/extract_dataset.py`
- Audits low-light preprocessing (`experiments/test_clahe_detection.py`) and **rejects CLAHE** because it reduced hand detection by **2.99 percentage points**
- Splits data into train, validation, and held-out test (**81 clips**, 3 per class) via `training/create_split.py`
- Engineers palm-normalized, velocity-augmented features (**4,454 features/video**) for model benchmarking
- Adds canonical 3D hand-shape geometry (fingertip extensions, thumb-pinch distances, curl ratios) to form the V4 representation (**5,940 features/video**) targeting confused pairs such as `father` vs. `mother` and `she` vs. `he`

---

## Data Analysis & Visualization

### 1. Temporal Detection & Landmark Movement (`experiments/plot_landmark_movement.py`)
Inspects MediaPipe hand-detection continuity (binary detected/not-detected timeline across ~2.2 seconds, showing continuous tracking from roughly `0.13s` to `1.40s`) alongside normalized **X (horizontal)** and **Y (vertical)** trajectories for the **Wrist**, **Index fingertip**, and **Middle fingertip**.

### 2. Low-Light Preprocessing Check (`experiments/test_clahe_detection.py`)
Tests whether CLAHE contrast enhancement improves MediaPipe hand detection on the same test video:

| Condition | Frames Detected | Detection Rate | Difference |
|---|---:|---:|---:|
| Original (Raw Baseline) | 38 / 67 | 56.72% | Reference (0.00 pp) |
| CLAHE Enhanced | 36 / 67 | 53.73% | **-2.99 pp** |

CLAHE **reduced** hand detection and was excluded from the live inference pipeline.

### 3. Baseline Error & Prediction-Bias Analysis (`experiments/analyze_errors.py`)
The baseline model achieved **44.44% test accuracy (36/81)** with **0.57 macro precision**, **0.44 macro recall**, and **0.46 macro F1**.

- **Strong prediction bias:** `friend` was predicted **19 times** (only 3 actual test clips; precision `0.05`) and `market` was predicted **13 times** (precision `0.23`), followed by `yes` (`5`), `father` (`4`), and `he` (`4`).
- **Top confused pairs (2 errors each):** `drink → water`, `mother → father`, `where → market`, `today → yes`, `she → he`, `help → market`.
- **Single-error pairs (1 each):** `drink → friend`, `food → friend`, `food → eat`, `father → friend`, `eat → friend`, `eat → food`, `go → market`, `go → mother`, `friend → market`.
- **Zero-F1 classes in baseline:** `drink`, `mother`, `she`, `today`, and `what` (`0.00` F1 each).

### 4. Feature & Model Benchmark (`experiments/benchmark_experiments.py` & `experiments/test_v4_handshape.py`)

| Configuration | Features / Video | Val Acc | Test Acc | Macro-F1 | Max Bias (`friend`) |
|---|---:|---:|---:|---:|---:|
| 0. Baseline Raw + RBF SVM | Raw | 59.26% | 44.44% | 46.21% | 19 / 81 |
| 1. Norm+Vel + RBF SVM (`C=3`) | 4,454 | 68.52% | 45.68% | 49.67% | 21 / 81 |
| 2. Norm+Vel + Linear SVM | 4,454 | 79.63% | 50.62% | 55.10% | 23 / 81 |
| 3. Norm+Vel + LogisticReg (`L2`) | 4,454 | 79.63% | 50.62% | 55.30% | 23 / 81 |
| 4. Norm+Vel + MLP Neural Net | 4,454 | 74.07% | 44.44% | 45.84% | 19 / 81 |
| 5. Norm+Vel + ExtraTrees | 4,454 | 87.04% | 59.26% | 65.65% | 23 / 81 |
| **V4 Final: Handshape + ExtraTrees** | **5,940** | **87.04%** | **88.89%** | **88.24%** | — |

### 5. Target 5 Hard Classes: Baseline vs. V4 (`experiments/test_v4_handshape.py`)

| Class | Baseline Precision / Recall / F1 | V4 Precision / Recall / F1 |
|---|---:|---:|
| `she` | 0.00 / 0.00 / 0.00 | **1.00 / 1.00 / 1.00** |
| `mother` | 0.00 / 0.00 / 0.00 | **1.00 / 1.00 / 1.00** |
| `father` | 0.50 / 0.67 / 0.57 | **1.00 / 1.00 / 1.00** |
| `no` | 1.00 / 0.67 / 0.80 | **1.00 / 1.00 / 1.00** |
| `yes` | 0.40 / 0.67 / 0.50 | **0.75 / 1.00 / 0.86** |

---

## Visualization Screenshots

> *Note: Earlier plot/terminal titles show `SIGNOVA`, the project's former internal name before being renamed to **MeiKural**.*

### 1. Hand Detection Over Time

![Hand Detection Over Time](Visualizations/01_hand_detection_over_time.png)

### 2. Landmark Horizontal Movement (X Coordinate)

![Landmark Horizontal Movement](Visualizations/02_landmark_horizontal_movement.png)

### 3. Landmark Vertical Movement (Y Coordinate)

![Landmark Vertical Movement](Visualizations/03_landmark_vertical_movement.png)

### 4. CLAHE Low-Light Experiment Output

![CLAHE Experiment Output](Visualizations/04_clahe_experiment_output.png)

### 5. Preprocessing Cleaning Check: CLAHE vs. Raw Baseline

![CLAHE vs Raw Baseline](Visualizations/05_clahe_vs_raw_baseline_chart.png)

### 6. Baseline Prediction Bias & Top Confused Pairs

![Baseline Bias and Confused Pairs](Visualizations/06_baseline_bias_and_confused_pairs.png)

### 7. Baseline Per-Class Classification Report (27 ISL Classes)

![Baseline 27-Class Classification Report](Visualizations/07_baseline_27class_classification_report.png)

### 8. Model Benchmark Comparison & V4 Hand-Shape Results

![Model Benchmark and V4 Results](Visualizations/08_model_benchmark_and_v4_results.png)

---

## Key Insights

1. **Canonical 3D hand-shape features drove the biggest accuracy jump:** Adding fine finger-geometry features (`4,454 → 5,940`) to `ExtraTreesClassifier` lifted test accuracy from **59.26%** (`Norm+Vel + ExtraTrees`) to **88.89%** (**72/81** clips) and Macro-F1 from **65.65%** to **88.24%**, even though validation accuracy remained **87.04%**.
2. **Baseline error patterns pinpointed the exact fix:** The raw baseline (**44.44%**, 36/81) collapsed heavily toward `friend` (19 predictions) and `market` (13 predictions), with zero F1 on `drink`, `mother`, `she`, `today`, and `what`.
3. **Target confused classes recovered completely:** On the 5 evaluated hard classes, `she`, `mother`, `father`, and `no` reached **1.00 F1** in V4, while `yes` rose from **0.50** to **0.86 F1** (recall `1.00`).
4. **ExtraTrees outperformed linear and neural alternatives:** Under the identical `Norm+Vel` feature set, `ExtraTrees` achieved **87.04% val / 59.26% test / 65.65% Macro-F1**, outperforming RBF SVM (`45.68%` test), Linear SVM (`50.62%`), Logistic Regression (`50.62%`), and MLP (`44.44%`).
5. **CLAHE degraded MediaPipe detection:** Adaptive contrast enhancement reduced detected frames from **38/67 (56.72%)** to **36/67 (53.73%)**, a **-2.99 percentage point** drop, showing why preprocessing must be validated empirically before entering production.
6. **Closed-set & environment constraints:** `models/signova_et_v5.pkl` (and frozen V4 `signova_et_v4.pkl`) requires `scikit-learn==1.10.0` (older versions such as `1.8.0` raise `Tree.__cinit__` `TypeError`), and closed-set probabilities sum to `1.0`, meaning unfamiliar signs rely on the `0.25/0.15` confidence-margin gate until an explicit webcam `UNKNOWN` class is added in V6. See [`models/MODEL_CARD_V5.md`](models/MODEL_CARD_V5.md) for V5 metrics and domain caveats.

---

## Recommendations

- **Keep CLAHE disabled** in the live pipeline based on the `-2.99 pp` detection drop; evaluate alternative low-light fixes (such as gamma correction) against the same frame-detection benchmark before adopting them.
- **Add an Unknown/Margin rejection gate in `app.py`:** Raise the confidence cutoff (e.g., starting around `0.45`) and enforce a Top-1 vs. Top-2 margin check (starting around `0.15`), calibrated on held-out and out-of-vocabulary clips, so unfamiliar signs output `Unknown / Not in vocab`.
- **Expand vocabulary with an explicit `UNKNOWN` class (V6):** V5 (`v1.2.0`) expanded to 28 classes (`hospital`, `91.36%` `ISL500` test, `98.2% @ 70.4%` gated); V6 will collect varied webcam non-sign clips and revisit `okay` once cross-signer clips are available.
- **Decouple future languages downstream:** Keep the vision model outputting language-agnostic ISL gloss tokens so Tamil and Hindi (which share SOV word order with ISL) can be added as grammar/TTS adapters without retraining the classifier.
- **Preserve reproducibility & repo scalability:** Keep `requirements.txt` pinned to `scikit-learn==1.10.0`. V5 compresses down to `6.06 MiB` (`compress=3`); move frozen `models/signova_et_v4.pkl` (`55.49 MB`) to **GitHub Releases** before future model versions grow large.

---

## Project Folder Structure

```text
Meikural/
│
├── .gitignore
├── .streamlit/
│   └── config.toml
├── README.md
├── app.py
├── emotion_tracker.py
├── isl_translator.py
├── packages.txt
├── realtime_prediction.py
├── requirements.txt
├── signova_features.py
│
├── assets/
│   └── meikural_logo.png
│
├── models/
│   ├── face_landmarker.task
│   ├── hand_landmarker.task
│   ├── signova_et_v5.pkl      # active 28-class model (6.06 MiB)
│   └── signova_et_v4.pkl      # frozen 27-class baseline
│
├── training/
│   ├── create_split.py
│   ├── download_dataset.py
│   ├── extract_dataset.py
│   └── train_model_v4.py
│
├── experiments/
│   ├── analyze_errors.py
│   ├── benchmark_experiments.py
│   ├── plot_landmark_movement.py
│   ├── test_clahe_detection.py
│   ├── test_gamma_detection.py
│   ├── test_v3_robustness.py
│   └── test_v4_handshape.py
│
└── Visualizations/
    ├── 01_hand_detection_over_time.png
    ├── 02_landmark_horizontal_movement.png
    ├── 03_landmark_vertical_movement.png
    ├── 04_clahe_experiment_output.png
    ├── 05_clahe_vs_raw_baseline_chart.png
    ├── 06_baseline_bias_and_confused_pairs.png
    ├── 07_baseline_27class_classification_report.png
    └── 08_model_benchmark_and_v4_results.png
```

---

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

*(If PowerShell resolves `python` outside `.venv`, run `.\.venv\Scripts\python.exe -m streamlit run app.py`.)*

Optional desktop OpenCV mode:

```powershell
python realtime_prediction.py
```

To run scripts inside `experiments/` that import root modules (such as `signova_features.py`), invoke them as modules:

```powershell
.\.venv\Scripts\python.exe -m experiments.test_v4_handshape
```

### Optional: Gemini Cloud Grammar Refinement
Create `.streamlit/secrets.toml` locally (**do not commit this file to GitHub**):

```toml
GEMINI_API_KEY = "your-api-key"
```

---

## Conclusion

MeiKural combines real-time MediaPipe hand and face landmark tracking, canonical 3D hand-shape classification (`ExtraTreesClassifier` V4), facial-expression prosody modulation, and an offline-first hybrid ISL-to-English grammar engine. Systematic error analysis, preprocessing testing, and model benchmarking raised test accuracy from **44.44% (baseline)** to **59.26% (`Norm+Vel + ExtraTrees`)** and **88.89% (`88.24%` Macro-F1)** in V4 across 27 ISL classes (81 test clips), while empirically rejecting CLAHE (`-2.99 pp`). Future work focuses on open-set `UNKNOWN` sign handling, expanding vocabulary beyond 27 words, and plugging in Tamil and Hindi translation/TTS adapters without retraining the vision model.

---

## Limitations & Responsible Use

- **27-word isolated vocabulary:** Evaluates 81 held-out test clips (3 per class; 1 clip is ~1.23 pp). Future V5 work targets signer-independent splits and stratified cross-validation.
- **Closed-set classification:** Inference now applies a calibrated confidence + Top-1/Top-2 margin gate (`0.25 / 0.15` via `prediction_gate.py`) to flag ambiguous predictions as `Unknown / Not in vocab`; full out-of-vocabulary rejection still needs an explicit `UNKNOWN` class in V5.
- **Assistive prototype:** Intended for accessibility research and prototyping, not as a replacement for certified ISL interpreters.

## License

This project's source code is licensed under the [MIT License](LICENSE). Third-party datasets (such as `isl_isolated_40words`) and pre-trained models (MediaPipe `.task` files) remain subject to their respective licenses and terms.

## Author

- **Name:** Priyadharshan Sivakumar
- **Student ID:** AF05311608
- **Organization:** Anudip Foundation
- **Course:** AIML
- **Batch Code:** ANP-D7444
- **Course Instructor & Project Guidance:** Divya Murugan
