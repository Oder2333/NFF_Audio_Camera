# Model Card

## Intended Use

This project estimates speech-based arousal and valence from audio. The intended use is research and demonstration of an audio branch in a multimodal driver-state estimation system.

The model should be treated as an affective-state feature extractor, not as a standalone decision system for safety-critical takeover readiness.

## Inputs

- Mono or stereo speech audio.
- Audio is loaded with `librosa` and resampled to 16 kHz.
- Features are extracted from a fixed 3-second centered window.

## Outputs

The prediction script can output:

- arousal: `high` or `low`,
- dimensional valence: `positive` or `negative`,
- emotion-derived valence: `positive` or `negative`.

## Feature Groups

The hand-crafted feature extractor includes:

- pitch/F0 statistics,
- RMS energy statistics,
- pause and silence ratios,
- zero-crossing rate,
- spectral centroid, bandwidth, rolloff, contrast, flatness,
- harmonic-to-percussive ratio,
- MFCC summaries,
- mel spectrogram summaries,
- Teager energy operator,
- approximate jitter and shimmer.

## Label Protocols

### Dimensional Arousal

```text
high = arousal_norm > 0.5
low = arousal_norm < 0.5
```

Samples exactly equal to `0.5` are excluded.

### Dimensional Valence

```text
positive = valence_norm > 0.5
negative = valence_norm < 0.5
```

Samples exactly equal to `0.5` are excluded.

### Emotion-Derived Valence

```text
positive = happy + neutral
negative = angry + sad
```

This protocol follows a common binary valence setup in speech-emotion literature. It is easier than direct dimensional valence prediction because the label is derived from discrete emotion categories.

## Current Metrics

| Task | Model | Stratified CV Accuracy | Session-Group CV Accuracy |
| --- | --- | ---: | ---: |
| Arousal | Linear SVM | 0.775 | 0.769 |
| Dimensional valence | Linear SVM | 0.578 | 0.539 |
| Emotion-derived valence | RBF SVM | 0.718 | 0.684 |

Session-group CV is the more conservative estimate.

## Known Limitations

- Speech-only valence prediction is weak compared with multimodal or text-aware methods.
- RBF SVM improves accuracy but is less directly interpretable than linear SVM.
- The emotion-derived valence protocol improves performance but changes the task definition.
- IEMOCAP is acted emotional speech and may not fully represent real driver speech.
- The model should be recalibrated before use on in-car audio or real driver data.

## Safety Note

For driver takeover readiness, speech arousal/valence should be fused with visual attention, ECG, GSR, fatigue, and driving-context signals. It should not be used as the only criterion for determining whether a driver can safely take over.
