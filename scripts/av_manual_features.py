from __future__ import annotations

from pathlib import Path
from typing import Dict

import librosa
import numpy as np


TARGET_SR = 16000
TARGET_DURATION = 3.0
FRAME_LENGTH = 2048
HOP_LENGTH = 512
N_MFCC = 13


def fix_length_center(y: np.ndarray, target_num_samples: int) -> np.ndarray:
    """Center-crop long clips and right-pad short clips."""
    if len(y) > target_num_samples:
        start = (len(y) - target_num_samples) // 2
        return y[start : start + target_num_samples]

    if len(y) < target_num_samples:
        return np.pad(y, (0, target_num_samples - len(y)), mode="constant")

    return y


def safe_mean(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else np.nan


def safe_std(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x)) if len(x) else np.nan


def safe_min(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.min(x)) if len(x) else np.nan


def safe_max(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.max(x)) if len(x) else np.nan


def count_pause_segments(silent_frames: np.ndarray) -> list[int]:
    pause_lengths = []
    current = 0

    for is_silent in silent_frames:
        if is_silent:
            current += 1
        elif current:
            pause_lengths.append(current)
            current = 0

    if current:
        pause_lengths.append(current)

    return pause_lengths


def extract_manual_features(
    audio_path: str | Path,
    target_sr: int = TARGET_SR,
    target_duration: float = TARGET_DURATION,
) -> Dict[str, float]:
    """Extract interpretable, hand-crafted acoustic features from one audio file."""
    audio_path = Path(audio_path)
    y, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    original_duration = len(y) / sr
    y = fix_length_center(y, int(target_sr * target_duration))

    if np.max(np.abs(y)) < 1e-8:
        raise ValueError(f"Silent or invalid audio: {audio_path}")

    features: Dict[str, float] = {
        "duration_sec": float(original_duration),
    }

    f0 = None
    voiced_flag = None
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            frame_length=FRAME_LENGTH,
            hop_length=HOP_LENGTH,
        )
        valid_f0 = f0[np.isfinite(f0)]
    except Exception:
        valid_f0 = np.asarray([], dtype=float)

    features["f0_mean"] = safe_mean(valid_f0)
    features["f0_std"] = safe_std(valid_f0)
    features["f0_min"] = safe_min(valid_f0)
    features["f0_max"] = safe_max(valid_f0)
    features["f0_range"] = (
        features["f0_max"] - features["f0_min"]
        if np.isfinite(features["f0_max"]) and np.isfinite(features["f0_min"])
        else np.nan
    )
    features["voiced_ratio"] = float(np.mean(voiced_flag)) if voiced_flag is not None else np.nan

    if len(valid_f0) >= 2:
        periods = 1.0 / valid_f0
        period_diff = np.abs(np.diff(periods))
        features["f0_slope"] = float(np.polyfit(np.arange(len(valid_f0)), valid_f0, 1)[0])
        features["jitter_local"] = safe_mean(period_diff) / safe_mean(periods)
    else:
        features["f0_slope"] = np.nan
        features["jitter_local"] = np.nan

    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    features["rms_mean"] = safe_mean(rms)
    features["rms_std"] = safe_std(rms)
    features["rms_min"] = safe_min(rms)
    features["rms_max"] = safe_max(rms)
    features["rms_range"] = features["rms_max"] - features["rms_min"]

    valid_rms = rms[np.isfinite(rms) & (rms > 1e-8)]
    if len(valid_rms) >= 2:
        features["shimmer_rms_local"] = safe_mean(np.abs(np.diff(valid_rms))) / safe_mean(valid_rms)
    else:
        features["shimmer_rms_local"] = np.nan

    silence_threshold = 0.1 * np.max(rms)
    silent_frames = rms < silence_threshold
    pause_lengths = count_pause_segments(silent_frames)
    pause_durations = [length * HOP_LENGTH / sr for length in pause_lengths]

    features["silence_ratio"] = float(np.mean(silent_frames))
    features["speech_ratio"] = 1.0 - features["silence_ratio"]
    features["pause_count"] = float(len(pause_lengths))
    features["pause_mean_duration"] = safe_mean(pause_durations)
    features["pause_max_duration"] = safe_max(pause_durations)

    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    features["zcr_mean"] = safe_mean(zcr)
    features["zcr_std"] = safe_std(zcr)

    centroid = librosa.feature.spectral_centroid(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        roll_percent=0.85,
    )[0]
    contrast = librosa.feature.spectral_contrast(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    flatness = librosa.feature.spectral_flatness(
        y=y,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]

    features["spectral_centroid_mean"] = safe_mean(centroid)
    features["spectral_centroid_std"] = safe_std(centroid)
    features["spectral_bandwidth_mean"] = safe_mean(bandwidth)
    features["spectral_bandwidth_std"] = safe_std(bandwidth)
    features["spectral_rolloff_mean"] = safe_mean(rolloff)
    features["spectral_rolloff_std"] = safe_std(rolloff)
    features["spectral_contrast_mean"] = safe_mean(contrast)
    features["spectral_contrast_std"] = safe_std(contrast)
    features["spectral_flatness_mean"] = safe_mean(flatness)
    features["spectral_flatness_std"] = safe_std(flatness)

    harmonic, percussive = librosa.effects.hpss(y)
    harmonic_energy = float(np.mean(harmonic**2))
    percussive_energy = float(np.mean(percussive**2))
    features["harmonic_to_percussive_ratio"] = harmonic_energy / (percussive_energy + 1e-12)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )
    for i in range(N_MFCC):
        features[f"mfcc_{i + 1}_mean"] = safe_mean(mfcc[i])
        features[f"mfcc_{i + 1}_std"] = safe_std(mfcc[i])

    features["mfcc_mean_avg"] = safe_mean([features[f"mfcc_{i + 1}_mean"] for i in range(N_MFCC)])
    features["mfcc_std_avg"] = safe_mean([features[f"mfcc_{i + 1}_std"] for i in range(N_MFCC)])

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=64,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features["mel_db_mean"] = safe_mean(mel_db)
    features["mel_db_std"] = safe_std(mel_db)
    features["mel_db_min"] = safe_min(mel_db)
    features["mel_db_max"] = safe_max(mel_db)

    teo = y[1:-1] ** 2 - y[:-2] * y[2:]
    teo_abs = np.abs(teo)
    features["teo_abs_mean"] = safe_mean(teo_abs)
    features["teo_abs_std"] = safe_std(teo_abs)
    features["teo_abs_max"] = safe_max(teo_abs)

    return features
