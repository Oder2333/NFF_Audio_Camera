# Speech-Based Arousal and Valence Estimation

This project builds an interpretable speech-emotion module for estimating **arousal** and **valence** from audio. It was developed as one branch of a multimodal driver-state estimation pipeline, where speech features can be fused with vision, ECG, and GSR signals for takeover-readiness analysis.

The repository focuses on hand-crafted acoustic features rather than end-to-end deep learning, so the model behavior can be explained through pitch, energy, spectral, voice-quality, and timbre-related descriptors.

## Highlights

- Extracts interpretable acoustic features from speech audio:
  F0, RMS energy, pauses, ZCR, spectral shape, MFCC, mel summaries, TEO, approximate jitter and shimmer.
- Trains arousal and valence classifiers on IEMOCAP-style annotations.
- Compares two valence protocols:
  - **Dimensional valence** from `valence_norm`.
  - **Emotion-derived valence** from `happy/neutral` vs `angry/sad`, following a common paper-style binary valence setup.
- Reports both random stratified cross-validation and stricter session-group cross-validation.
- Provides a single-audio prediction script for testing new speech samples.

## Results

Local experimental results:

| Task | Label Protocol | Model | Stratified CV Accuracy | Session-Group CV Accuracy |
| --- | --- | --- | ---: | ---: |
| Arousal | `arousal_norm > 0.5` vs `< 0.5` | Linear SVM | 0.775 | 0.769 |
| Dimensional valence | `valence_norm > 0.5` vs `< 0.5` | Linear SVM | 0.578 | 0.539 |
| Emotion-derived valence | `happy/neutral` vs `angry/sad` | RBF SVM | 0.718 | 0.684 |

The emotion-derived valence protocol improves performance substantially because it turns valence into a cleaner emotion-category classification task. The dimensional valence task is harder because it uses continuous annotation scores directly.

## Why This Matters

In driver takeover scenarios, speech emotion is not enough to decide whether a driver is ready to take control. However, it can provide useful affective-state evidence when combined with:

- visual attention and posture,
- ECG and GSR physiological signals,
- fatigue and distraction indicators,
- traffic and takeover context.

This repository implements the speech branch of that larger multimodal idea.

## Repository Structure

```text
scripts/
  av_manual_features.py              # Reusable hand-crafted acoustic feature extraction
  train_iemocap_av_manual.py         # Dimensional arousal and valence training
  train_iemocap_emotion_valence.py   # Emotion-derived valence training
  predict_audio_av.py                # Predict arousal/valence for a new audio file
  extract_basic_features.py          # Earlier exploratory feature extraction
  plot_feature_results.py            # Earlier plotting utilities

docs/
  model_card.md                      # Model assumptions, metrics, and limitations
  reproducibility.md                 # How to reproduce the experiments

download_iemocap_hf.py               # Optional IEMOCAP export helper
check_iemocap_audio_quality.py       # Audio quality checks
requirements.txt
```

Large data and generated outputs are intentionally excluded from GitHub.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data Preparation

Raw IEMOCAP audio is not included in this repository due to dataset licensing and file size.

Expected local layout:

```text
data/IEMOCAP_HF_export/
  iemocap_manifest.csv
  wavs/
```

Expected manifest columns:

- `path`
- `original_file`
- `major_emotion`
- `arousal_norm`
- `valence_norm`

## Train Dimensional Arousal and Valence

```powershell
.\.venv\Scripts\python.exe scripts\train_iemocap_av_manual.py --samples-per-class 300
```

This creates:

```text
outputs/models/iemocap_manual_av/
outputs/features/iemocap_av_manual_features_300_per_class.csv
data/processed/iemocap_arousal_300_per_class_manifest.csv
data/processed/iemocap_valence_300_per_class_manifest.csv
```

## Train Emotion-Derived Valence

```powershell
.\.venv\Scripts\python.exe scripts\train_iemocap_emotion_valence.py --samples-per-emotion 300
```

Label mapping:

```text
positive = happy + neutral
negative = angry + sad
```

This creates:

```text
outputs/models/iemocap_emotion_valence/
outputs/features/iemocap_emotion_valence_manual_features.csv
data/processed/iemocap_emotion_valence_manifest.csv
```

Use the maximum balanced emotion count:

```powershell
.\.venv\Scripts\python.exe scripts\train_iemocap_emotion_valence.py --samples-per-emotion 0
```

## Predict a New Audio File

Dimensional arousal + dimensional valence:

```powershell
.\.venv\Scripts\python.exe scripts\predict_audio_av.py "path\to\audio.wav"
```

Dimensional arousal + emotion-derived valence:

```powershell
.\.venv\Scripts\python.exe scripts\predict_audio_av.py "path\to\audio.wav" --emotion-valence-model outputs\models\iemocap_emotion_valence\emotion_valence_best.joblib
```

## Validation Protocols

Two validation settings are reported:

- **Stratified CV**: randomly splits samples while preserving class balance.
- **Session-group CV**: keeps each IEMOCAP session isolated between train and test folds.

Session-group CV is stricter and closer to testing on unseen speakers or recording sessions.

## What Should Be Uploaded to GitHub

Upload:

- Python scripts,
- `README.md`,
- `requirements.txt`,
- `.gitignore`,
- `docs/`,
- lightweight directory notes such as `data/README.md` and `outputs/README.md`.

Do not upload:

- IEMOCAP raw audio,
- generated feature CSVs,
- trained `.joblib` model files,
- `.venv`,
- large figures or local experiment caches.

## Limitations

- Valence from speech alone is difficult, especially when using continuous `valence_norm` annotations.
- Emotion-derived valence performs better but represents a different task: category-derived positive/negative affect.
- This module should not be used alone for safety-critical driver takeover decisions.

See [docs/model_card.md](docs/model_card.md) for a more detailed discussion.
