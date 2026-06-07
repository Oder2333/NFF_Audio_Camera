from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm


INPUT_CSV = Path("data/processed/demo_20_per_class_manifest.csv")

OUTPUT_DIR = Path("outputs/features")
DETAIL_CSV = OUTPUT_DIR / "emotion_features_20_per_class.csv"
SUMMARY_CSV = OUTPUT_DIR / "emotion_feature_summary_by_label.csv"
COMPACT_CSV = OUTPUT_DIR / "emotion_feature_summary_compact.csv"

TARGET_SR = 16000
TARGET_DURATION = 3.0
TARGET_NUM_SAMPLES = int(TARGET_SR * TARGET_DURATION)

FRAME_LENGTH = 2048
HOP_LENGTH = 512
N_MFCC = 13


def fix_length_center(y: np.ndarray, target_num_samples: int) -> np.ndarray:
    """把音频统一到固定长度：长的从中间裁剪，短的右侧补零。"""
    if len(y) > target_num_samples:
        start = (len(y) - target_num_samples) // 2
        end = start + target_num_samples
        return y[start:end]

    if len(y) < target_num_samples:
        pad_width = target_num_samples - len(y)
        return np.pad(y, (0, pad_width), mode="constant")

    return y


def safe_mean(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(np.mean(x))


def safe_std(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(np.std(x))


def safe_min(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(np.min(x))


def safe_max(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return float(np.max(x))


def count_pause_segments(silent_frames: np.ndarray):
    """统计连续静音片段数量和长度。"""
    pause_lengths = []
    current = 0

    for is_silent in silent_frames:
        if is_silent:
            current += 1
        else:
            if current > 0:
                pause_lengths.append(current)
                current = 0

    if current > 0:
        pause_lengths.append(current)

    return pause_lengths


def extract_features(audio_path: Path):
    # 读取音频：统一单声道、16 kHz
    y, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)

    original_duration = len(y) / sr

    # 统一到 3 秒，和你之前模型输入逻辑保持一致
    y = fix_length_center(y, TARGET_NUM_SAMPLES)

    # 防止全零音频导致错误
    if np.max(np.abs(y)) < 1e-8:
        raise ValueError(f"Silent or invalid audio: {audio_path}")

    features = {}

    features["duration_sec"] = float(original_duration)

    # =========================
    # 1. F0 / pitch 特征
    # =========================
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
            frame_length=FRAME_LENGTH,
            hop_length=HOP_LENGTH,
        )

        valid_f0 = f0[np.isfinite(f0)]

        features["f0_mean"] = safe_mean(valid_f0)
        features["f0_std"] = safe_std(valid_f0)
        features["f0_min"] = safe_min(valid_f0)
        features["f0_max"] = safe_max(valid_f0)
        features["f0_range"] = (
            features["f0_max"] - features["f0_min"]
            if np.isfinite(features["f0_max"]) and np.isfinite(features["f0_min"])
            else np.nan
        )

        if len(valid_f0) >= 2:
            x = np.arange(len(valid_f0))
            features["f0_slope"] = float(np.polyfit(x, valid_f0, 1)[0])
        else:
            features["f0_slope"] = np.nan

        features["voiced_ratio"] = float(np.mean(voiced_flag)) if voiced_flag is not None else np.nan

    except Exception:
        features["f0_mean"] = np.nan
        features["f0_std"] = np.nan
        features["f0_min"] = np.nan
        features["f0_max"] = np.nan
        features["f0_range"] = np.nan
        features["f0_slope"] = np.nan
        features["voiced_ratio"] = np.nan

    # =========================
    # 2. RMS 能量特征
    # =========================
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

    # 静音比例：用 RMS 最大值的 10% 作为相对阈值
    silence_threshold = 0.1 * np.max(rms)
    silent_frames = rms < silence_threshold

    features["silence_ratio"] = float(np.mean(silent_frames))
    features["speech_ratio"] = 1.0 - features["silence_ratio"]

    pause_lengths = count_pause_segments(silent_frames)
    pause_durations = [
        length * HOP_LENGTH / sr
        for length in pause_lengths
    ]

    features["pause_count"] = len(pause_lengths)
    features["pause_mean_duration"] = safe_mean(pause_durations)
    features["pause_max_duration"] = safe_max(pause_durations)

    # =========================
    # 3. ZCR 过零率
    # =========================
    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
    )[0]

    features["zcr_mean"] = safe_mean(zcr)
    features["zcr_std"] = safe_std(zcr)

    # =========================
    # 4. 频谱特征
    # =========================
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

    features["spectral_centroid_mean"] = safe_mean(centroid)
    features["spectral_centroid_std"] = safe_std(centroid)
    features["spectral_bandwidth_mean"] = safe_mean(bandwidth)
    features["spectral_bandwidth_std"] = safe_std(bandwidth)
    features["spectral_rolloff_mean"] = safe_mean(rolloff)
    features["spectral_rolloff_std"] = safe_std(rolloff)
    features["spectral_contrast_mean"] = safe_mean(contrast)
    features["spectral_contrast_std"] = safe_std(contrast)

    # =========================
    # 5. MFCC 特征
    # =========================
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

    # MFCC 总体摘要，方便演示时使用
    features["mfcc_mean_avg"] = safe_mean([features[f"mfcc_{i + 1}_mean"] for i in range(N_MFCC)])
    features["mfcc_std_avg"] = safe_mean([features[f"mfcc_{i + 1}_std"] for i in range(N_MFCC)])

    # =========================
    # 6. Mel 频谱摘要
    # =========================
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

    # =========================
    # 7. TEO 特征
    # =========================
    # Teager Energy Operator:
    # psi[x(n)] = x(n)^2 - x(n-1) * x(n+1)
    teo = y[1:-1] ** 2 - y[:-2] * y[2:]
    teo_abs = np.abs(teo)

    features["teo_abs_mean"] = safe_mean(teo_abs)
    features["teo_abs_std"] = safe_std(teo_abs)
    features["teo_abs_max"] = safe_max(teo_abs)

    return features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    rows = []

    print("Input manifest:")
    print(INPUT_CSV)
    print()
    print("Total files:", len(df))
    print()

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
        audio_path = Path(row["path"])

        try:
            features = extract_features(audio_path)

            output_row = {
                "path": row["path"],
                "label": row["label"],
                "dataset": row["dataset"],
                "audio_type": row["audio_type"],
            }

            output_row.update(features)
            rows.append(output_row)

        except Exception as e:
            print(f"Failed: {audio_path}")
            print(f"Reason: {e}")

    feature_df = pd.DataFrame(rows)

    feature_df.to_csv(DETAIL_CSV, index=False, encoding="utf-8-sig")

    # 按 label 汇总：每个情绪类别的均值和标准差
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()

    summary_df = feature_df.groupby("label")[numeric_cols].agg(["mean", "std"])
    summary_df.columns = [
        f"{col}_{stat}"
        for col, stat in summary_df.columns
    ]
    summary_df = summary_df.reset_index()

    summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")

    # 演示用紧凑表：只选最容易解释的特征
    compact_features = [
        "f0_mean",
        "f0_std",
        "f0_range",
        "rms_mean",
        "rms_std",
        "zcr_mean",
        "spectral_centroid_mean",
        "spectral_bandwidth_mean",
        "spectral_rolloff_mean",
        "silence_ratio",
        "speech_ratio",
        "voiced_ratio",
        "pause_count",
        "pause_mean_duration",
        "mfcc_mean_avg",
        "mfcc_std_avg",
        "mel_db_mean",
        "mel_db_std",
        "teo_abs_mean",
        "teo_abs_std",
    ]

    available_compact_features = [
        col for col in compact_features
        if col in feature_df.columns
    ]

    compact_df = feature_df.groupby("label")[available_compact_features].mean().reset_index()
    compact_df.to_csv(COMPACT_CSV, index=False, encoding="utf-8-sig")

    print()
    print("Feature extraction finished.")
    print()
    print("Saved detail features to:")
    print(DETAIL_CSV)
    print()
    print("Saved summary features to:")
    print(SUMMARY_CSV)
    print()
    print("Saved compact summary to:")
    print(COMPACT_CSV)
    print()
    print("Extracted samples:", len(feature_df))
    print()
    print("Samples per label:")
    print(feature_df["label"].value_counts())


if __name__ == "__main__":
    main()