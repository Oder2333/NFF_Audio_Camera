from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt


FEATURE_CSV = Path("outputs/features/emotion_feature_summary_compact.csv")
MANIFEST_CSV = Path("data/processed/demo_20_per_class_manifest.csv")

OUT_DIR = Path("outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 16000
TARGET_DURATION = 3.0
TARGET_NUM_SAMPLES = int(TARGET_SR * TARGET_DURATION)

N_MELS = 64
N_FFT = 2048
HOP_LENGTH = 512


def fix_length_center(y: np.ndarray, target_num_samples: int) -> np.ndarray:
    if len(y) > target_num_samples:
        start = (len(y) - target_num_samples) // 2
        end = start + target_num_samples
        return y[start:end]

    if len(y) < target_num_samples:
        pad_width = target_num_samples - len(y)
        return np.pad(y, (0, pad_width), mode="constant")

    return y


def plot_key_feature_bars():
    df = pd.read_csv(FEATURE_CSV)

    features = [
        ("f0_mean", "Mean F0 / Pitch"),
        ("f0_range", "F0 Range"),
        ("rms_mean", "RMS Energy"),
        ("spectral_centroid_mean", "Spectral Centroid"),
        ("silence_ratio", "Silence Ratio"),
    ]

    # 统一标签顺序，方便比较
    label_order = ["Angry", "Happy", "Fearful", "Disgusted", "Neutral", "Sad"]
    df["label"] = pd.Categorical(df["label"], categories=label_order, ordered=True)
    df = df.sort_values("label")

    for feature, title in features:
        plt.figure(figsize=(8, 5))
        plt.bar(df["label"], df[feature])
        plt.title(title)
        plt.xlabel("Emotion label")
        plt.ylabel(feature)
        plt.xticks(rotation=20)
        plt.tight_layout()

        out_path = OUT_DIR / f"{feature}_barplot.png"
        plt.savefig(out_path, dpi=300)
        plt.close()

        print(f"Saved: {out_path}")

    # 合并版，适合放进 PPT
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, (feature, title) in enumerate(features):
        ax = axes[i]
        ax.bar(df["label"], df[feature])
        ax.set_title(title)
        ax.set_xlabel("Emotion")
        ax.set_ylabel(feature)
        ax.tick_params(axis="x", rotation=25)

    # 第 6 个子图不用
    axes[-1].axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / "key_feature_barplots_combined.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def load_audio_fixed(audio_path: Path):
    y, sr = librosa.load(audio_path, sr=TARGET_SR, mono=True)
    y = fix_length_center(y, TARGET_NUM_SAMPLES)
    return y, sr


def compute_mel_db(y, sr):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db


def plot_average_mel_spectrograms():
    df = pd.read_csv(MANIFEST_CSV)

    label_order = ["Angry", "Happy", "Fearful", "Disgusted", "Neutral", "Sad"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, label in enumerate(label_order):
        label_df = df[df["label"] == label]

        mel_list = []

        for _, row in label_df.iterrows():
            audio_path = Path(row["path"])
            y, sr = load_audio_fixed(audio_path)
            mel_db = compute_mel_db(y, sr)
            mel_list.append(mel_db)

        avg_mel = np.mean(np.stack(mel_list, axis=0), axis=0)

        ax = axes[i]
        im = ax.imshow(avg_mel, aspect="auto", origin="lower")
        ax.set_title(f"{label} - Average Mel Spectrogram")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel bins")

    plt.tight_layout()
    out_path = OUT_DIR / "average_mel_spectrograms_by_label.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def compute_average_spectrum(y, sr):
    stft = librosa.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window="hann",
    )

    magnitude = np.abs(stft)

    # 对时间方向取平均，得到一条频谱曲线
    spectrum = np.mean(magnitude, axis=1)

    # 转成 dB，方便观察形状
    spectrum_db = librosa.amplitude_to_db(spectrum, ref=np.max)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    return freqs, spectrum_db


def plot_average_spectral_shapes():
    df = pd.read_csv(MANIFEST_CSV)

    label_order = ["Angry", "Happy", "Fearful", "Disgusted", "Neutral", "Sad"]

    plt.figure(figsize=(10, 6))

    for label in label_order:
        label_df = df[df["label"] == label]

        spectrum_list = []
        freqs = None

        for _, row in label_df.iterrows():
            audio_path = Path(row["path"])
            y, sr = load_audio_fixed(audio_path)

            freqs, spectrum_db = compute_average_spectrum(y, sr)
            spectrum_list.append(spectrum_db)

        avg_spectrum = np.mean(np.stack(spectrum_list, axis=0), axis=0)

        # 只看 0-8000 Hz，因为采样率 16kHz 时最高有效频率是 8000Hz
        plt.plot(freqs, avg_spectrum, label=label)

    plt.title("Average Spectral Shape by Emotion Label")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.xlim(0, 8000)
    plt.legend()
    plt.tight_layout()

    out_path = OUT_DIR / "average_spectral_shapes_by_label.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def plot_one_example_mel_per_label():
    df = pd.read_csv(MANIFEST_CSV)

    label_order = ["Angry", "Happy", "Fearful", "Disgusted", "Neutral", "Sad"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for i, label in enumerate(label_order):
        label_df = df[df["label"] == label].reset_index(drop=True)

        # 每类取第一条做例子
        row = label_df.iloc[0]
        audio_path = Path(row["path"])

        y, sr = load_audio_fixed(audio_path)
        mel_db = compute_mel_db(y, sr)

        ax = axes[i]
        ax.imshow(mel_db, aspect="auto", origin="lower")
        ax.set_title(f"{label} - One Example")
        ax.set_xlabel("Time frames")
        ax.set_ylabel("Mel bins")

    plt.tight_layout()
    out_path = OUT_DIR / "example_mel_spectrograms_by_label.png"
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def main():
    print("Creating feature visualizations...")
    plot_key_feature_bars()

    print()
    print("Creating average Mel Spectrograms...")
    plot_average_mel_spectrograms()

    print()
    print("Creating average spectral shape curves...")
    plot_average_spectral_shapes()

    print()
    print("Creating one-example Mel Spectrograms...")
    plot_one_example_mel_per_label()

    print()
    print("All figures saved to:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()