# Model Card — MeiKural V5 (`signova_et_v5.pkl`)

- **Artifact:** `models/signova_et_v5.pkl`
- **Size:** `6,358,769` bytes (`6.06 MiB`, serialized with `joblib.dump(..., compress=3)`)
- **SHA-256:** `a431f0efdf0ce91c6f093cdfd3edf8b7b76921ca11f5de17719a36e56b1c68bb`
- **Experiment ID:** `exp_v5_mf010_isl2x_leaf2` (`seed=42`)
- **Task:** Isolated word-level Indian Sign Language (ISL) classification (**28 classes**: 27 V4 classes + `hospital`)
- **Sequence & Feature Format:** `sequence_length=30`, `feature_version=canonical_handshape_v4` (`5,940` features)
- **Model:** `ExtraTreesClassifier(n_estimators=500, max_features=0.1, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)` with `sample_weight=2.0` on `ISL500` rows (`1.0` on `INCLUDE`/`CISLR`)
- **Runtime Gate (`prediction_gate.py`):** `DEFAULT_MIN_CONFIDENCE=0.25`, `DEFAULT_MIN_MARGIN=0.15` (entropy filtering evaluated and skipped because it reduced in-vocab coverage without improving selective accuracy)

## Training Data (`data/processed/signova_sequences_v5.npz`)

- Total clips: `585` (`444` train, `57` validation, `84` test) across `28` classes (`0` SHA-256 overlap between added clips and frozen `ISL500` val/test)
- Frozen `ISL500` base (`is_v4_base=True`): `270` train, `54` validation, `81` test (signer-independent)
- Added cross-dataset training clips (`INCLUDE` / `CISLR`) for existing V4 classes: `159` (train only)
- `hospital` (`20` `INCLUDE` + `1` `CISLR`): `15` train, `3` validation, `3` test (clip-level split; `INCLUDE` lacks verified signer IDs)

## Evaluation Summary

| Metric | V4 Baseline (`signova_et_v4.pkl`) | V5 (`signova_et_v5.pkl`) |
| :--- | :---: | :---: |
| `ISL500` Val (`n=54`, `seed=42`) | `87.04%` | `88.89%` (`48/54`) |
| `ISL500` Test (`n=81`, `seed=42`) | `88.89%` | `91.36%` (`74/81`) |
| `ISL500` Test Macro-F1 (`seed=42`) | `88.2` | `91.2` |
| 5-Boost Test Subset (`n=15`, `seed=42`) | `13/15` | `14/15` |
| Gate `0.25/0.15` Test (`seed=42`) | `55/81` (`67.9%`), `94.5%` acc, `6/9` err caught | `57/81` (`70.4%`), `98.2%` acc, `6/7` err caught |
| Gate `0.25/0.15` Val (`seed=42`) | `38/54` (`70.4%`), `92.1%` acc, `5/8` err caught | `44/54` (`81.5%`), `93.2%` acc, `3/6` err caught |
| 5-Seed `ISL500` Test (`0,7,21,42,99`) | `86.67 ± 1.21%` | `89.63 ± 1.26%` |
| `hospital` Val / Test (clip-level) | n/a | `2/3` (miss gated out) / `3/3` |
| `ISL500` Test FP as `hospital` | n/a | `0` |
| Unseen Sparse OOV Rej (`n=15`, gate) | n/a | `12/15` (`80.0%`) |
| Compressed Size (`compress=3`) | `3.22 MiB` (saved raw: `55.49 MB`) | `6.06 MiB` |

*Shortcut control:* Training on `ISL500 + hospital` without other `INCLUDE` classes (`exp_c0_mf010_shortcut`) misclassified `101/102` unused `INCLUDE` clips as `hospital` and was rejected.

## Known Limitations & Parked for V6

- **Closed-set probabilities & OOV handling:** No explicit `UNKNOWN` class yet; webcam non-sign clips are deferred to V6. Seeding `unknown` from 6 unrelated sparse ISL words lowered unseen-word OOV rejection (`12.0/15 → 11.2/15` over 5 seeds), so it was rejected.
- **`hospital` domain imbalance:** Only 6 of the 28 classes include `INCLUDE` training clips (`hospital`, `thank you`, `friend`, `school`, `hello`, `market`), and `hospital` validation/test is clip-level rather than verified signer-independent.
- **`okay` deferred:** Adding 21 flagged `INCLUDE` (`orig=alright`) + 2 accepted `okay` clips reduced 5-seed `ISL500` test accuracy (`89.63% → 87.65%`) via indirect drift into `INCLUDE`-heavy classes (`market`, `friend`, `thank you`), so `okay` is parked pending broader cross-signer data.
- **Security:** Joblib/pickle files can execute arbitrary code when deserialized. Only load `signova_et_v5.pkl` from this trusted repository and verify the `SHA-256` checksum above.
