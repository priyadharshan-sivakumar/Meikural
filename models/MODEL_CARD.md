> **Historical V4 baseline:** The active inference model is V5 (`models/signova_et_v5.pkl`) — see [`MODEL_CARD_V5.md`](MODEL_CARD_V5.md).

# Model Card — MeiKural V4 (`signova_et_v4.pkl`)

## Overview
- **Artifact:** `models/signova_et_v4.pkl`
- **Architecture:** `scikit-learn` `ExtraTreesClassifier`
- **Size:** 58,182,126 bytes (~55.49 MiB)
- **SHA-256:** `26d766c2d8d89f4a91b03a6c9d97d45caf6a3bc79ed784195d823f088207838a`
- **Serialization Runtime:** `scikit-learn==1.10.0`, `numpy==2.5.5`, `joblib==1.6.0` (loading with older `scikit-learn` versions such as `1.8.0` raises a `Tree.__cinit__` `TypeError`)
- **Legacy Naming Note:** `signova_` refers to the project's original internal name prior to rebranding to **MeiKural**.

## Task & Input/Output Contract
- **Task:** Isolated word-level Indian Sign Language (ISL) classification (27 classes).
- **Raw Input:** MediaPipe HandLandmarker 3D sequences shaped `(30, 128)` per clip (`training/extract_dataset.py`).
- **Engineered Features:** `signova_features.transform_sequences(...)` -> shape `(1, 5940)` (palm-normalized 3D coordinates, velocity, fingertip extensions, thumb-pinch distances, and curl ratios).
- **Output:** Class probabilities across 27 ISL word labels summing to `1.0`.

## Trained Classes (27)
`drink`, `eat`, `father`, `food`, `friend`, `go`, `he`, `hello`, `help`, `market`, `mother`, `no`, `please`, `school`, `she`, `sister`, `sit`, `student`, `tea`, `teacher`, `thank you`, `today`, `water`, `what`, `where`, `yes`, `you`

## Dataset & Evaluation Metrics
- **Dataset:** `isl_isolated_40words` (27 active classes used in V4; `training/download_dataset.py`).
- **Held-Out Test Set:** 81 clips (3 test clips per class). Each individual clip shifts overall accuracy by **~1.23 percentage points** (`1/81`), so small accuracy deltas should be read with that granularity in mind.

| Model / Feature Set | Features | Val Acc | Test Acc | Macro-F1 |
|---|---:|---:|---:|---:|
| Raw + RBF SVM (Baseline) | Raw | 59.26% | 44.44% | 46.21% |
| Norm+Vel + ExtraTrees | 4,454 | 87.04% | 59.26% | 65.65% |
| **V4 Canonical Handshape + ExtraTrees** | **5,940** | **87.04%** | **88.89%** | **88.24%** |

### Target 5 Confused Classes (Test Set, `support = 3` each)

| Class | Baseline F1 | V4 Precision | V4 Recall | V4 F1 |
|---|---:|---:|---:|---:|
| `she` | 0.00 | 1.00 | 1.00 | 1.00 |
| `mother` | 0.00 | 1.00 | 1.00 | 1.00 |
| `father` | 0.57 | 1.00 | 1.00 | 1.00 |
| `no` | 0.80 | 1.00 | 1.00 | 1.00 |
| `yes` | 0.50 | 0.75 | 1.00 | 0.86 |

### Preprocessing Findings
- **CLAHE Rejected:** Testing CLAHE on low-light video reduced MediaPipe hand detection from **38/67 (56.72%)** to **36/67 (53.73%)**, a **-2.99 percentage point** drop (`experiments/test_clahe_detection.py`). Raw frames are kept in inference.

## Limitations & Hosting Plan
- **Closed-Set Behavior:** `predict_proba()` distributes probability mass only across the 27 trained classes, so out-of-vocabulary gestures can trigger false predictions under low confidence thresholds. Planned fixes: confidence + Top-1/Top-2 margin gating (immediate) and an explicit `UNKNOWN` class (V5).
- **Small Evaluation Sample:** 3 test clips per class is suitable for initial prototyping; V5 should adopt signer-independent splits and stratified cross-validation.
- **Intended Use:** Assistive prototype only—not a substitute for certified ISL interpreters.
- **Distribution Size:** At ~55.49 MiB, the artifact sits under GitHub's 100 MiB single-file limit. Move future model versions (V5+) to **GitHub Releases** before approaching that cap.

## Security Note
Joblib/pickle files can execute arbitrary code when deserialized. Only load `signova_et_v4.pkl` from this trusted repository and verify its `SHA-256` checksum above.
