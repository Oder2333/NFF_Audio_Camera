# Reproducibility Notes

## Environment

The local experiments were run with:

```text
numpy==2.0.2
pandas==2.3.3
librosa==0.11.0
scikit-learn==1.6.1
joblib==1.5.3
tqdm==4.67.3
matplotlib==3.9.4
```

Install:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data Layout

```text
data/IEMOCAP_HF_export/
  iemocap_manifest.csv
  wavs/
```

The manifest should contain:

```text
path, original_file, major_emotion, arousal_norm, valence_norm
```

## Reproduce Dimensional Arousal and Valence

```powershell
.\.venv\Scripts\python.exe scripts\train_iemocap_av_manual.py --samples-per-class 300
```

The script:

1. removes samples at the exact threshold `0.5`,
2. samples 300 examples per class,
3. extracts manual acoustic features,
4. trains linear SVM models,
5. writes metrics and feature weights.

## Reproduce Emotion-Derived Valence

```powershell
.\.venv\Scripts\python.exe scripts\train_iemocap_emotion_valence.py --samples-per-emotion 300
```

The script:

1. samples 300 examples from each of `happy`, `neutral`, `angry`, and `sad`,
2. maps `happy/neutral` to positive and `angry/sad` to negative,
3. compares Logistic Regression, Linear SVM, RBF SVM, and Random Forest,
4. selects the best model by session-group balanced accuracy.

## Prediction

```powershell
.\.venv\Scripts\python.exe scripts\predict_audio_av.py "path\to\audio.wav"
```

With the emotion-derived valence model:

```powershell
.\.venv\Scripts\python.exe scripts\predict_audio_av.py "path\to\audio.wav" --emotion-valence-model outputs\models\iemocap_emotion_valence\emotion_valence_best.joblib
```

## Randomness

Training scripts default to `--random-state 42`. Changing the seed may slightly change sampled files and metrics.

## Generated Files

Generated feature CSVs, trained models, and figures are ignored by git. Recreate them locally with the scripts above.
