from pathlib import Path
import re
import shutil

import pandas as pd
import soundfile as sf
from datasets import load_dataset, Audio
from tqdm import tqdm


# ============================================================
# 1. 基础路径设置
# ============================================================

PROJECT_ROOT = Path(r"E:\NFF_Audio_Feature")
OUTPUT_ROOT = PROJECT_ROOT / "data" / "IEMOCAP_HF_export"
WAV_DIR = OUTPUT_ROOT / "wavs"
MANIFEST_PATH = OUTPUT_ROOT / "iemocap_manifest.csv"
SUMMARY_PATH = OUTPUT_ROOT / "iemocap_summary.txt"

DATASET_NAME = "AbstractTTS/IEMOCAP"


# ============================================================
# 2. 工具函数
# ============================================================

def safe_filename(name: str) -> str:
    """
    把 Hugging Face 里的 file 字段转换成安全文件名。
    """
    name = str(name)
    name = Path(name).stem
    name = re.sub(r'[<>:"/\\|?*]', "_", name)
    if not name:
        name = "unknown"
    return name


def normalize_1_to_5(value):
    """
    IEMOCAP 的 EmoAct / EmoVal / EmoDom 通常是 1-5 分。
    这里转换到 0-1，方便后续神经网络回归。
    """
    if value is None:
        return None
    try:
        value = float(value)
        return (value - 1.0) / 4.0
    except Exception:
        return None


def get_audio_info(wav_path: Path):
    """
    读取音频采样率和时长。
    如果 soundfile 读不了，就返回 None。
    """
    try:
        info = sf.info(str(wav_path))
        sampling_rate = int(info.samplerate)
        duration_sec = float(info.frames) / float(info.samplerate)
        channels = int(info.channels)
        return sampling_rate, duration_sec, channels
    except Exception:
        return None, None, None


def export_audio_without_decoding(audio_field, output_path: Path):
    """
    不使用 torchcodec 解码。
    直接把 Hugging Face Audio(decode=False) 返回的 bytes 写成文件。

    常见结构：
    audio_field = {
        "bytes": b"...",
        "path": "xxx.wav"
    }
    """
    if audio_field is None:
        raise ValueError("audio field is None.")

    audio_bytes = audio_field.get("bytes", None)
    audio_path = audio_field.get("path", None)

    if audio_bytes is not None:
        with open(output_path, "wb") as f:
            f.write(audio_bytes)
        return

    if audio_path is not None:
        src = Path(audio_path)
        if src.exists():
            shutil.copyfile(src, output_path)
            return

    raise ValueError(f"Cannot export audio. audio_field={audio_field}")


# ============================================================
# 3. 主程序
# ============================================================

def main():
    print("=" * 70)
    print("Loading Hugging Face dataset:")
    print(DATASET_NAME)
    print("=" * 70)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    # 数据之前已经下载过，这里通常会直接复用缓存，不会重新下载 1.4GB
    dataset_dict = load_dataset(DATASET_NAME)

    print("\nDataset structure:")
    print(dataset_dict)

    if "train" not in dataset_dict:
        raise RuntimeError("No train split found in this dataset.")

    ds = dataset_dict["train"]

    # 关键：关闭 audio 自动解码，避免 torchcodec / ffmpeg 问题
    ds = ds.cast_column("audio", Audio(decode=False))

    print("\nNumber of samples:", len(ds))
    print("Dataset columns:")
    print(ds.column_names)

    rows = []
    skipped = 0

    for idx, item in enumerate(tqdm(ds, desc="Exporting wav files")):
        try:
            original_file = item.get("file", f"sample_{idx}")
            file_id = safe_filename(original_file)

            wav_name = f"{idx:05d}_{file_id}.wav"
            wav_path = WAV_DIR / wav_name

            # 已经导出过就不重复写，节省时间
            if not wav_path.exists():
                export_audio_without_decoding(item["audio"], wav_path)

            sampling_rate, duration_sec, channels = get_audio_info(wav_path)

            emo_act = item.get("EmoAct")
            emo_val = item.get("EmoVal")
            emo_dom = item.get("EmoDom")

            row = {
                "path": str(wav_path),
                "filename": wav_name,
                "original_file": original_file,
                "transcription": item.get("transcription"),
                "major_emotion": item.get("major_emotion"),
                "gender": item.get("gender"),

                # 原始维度标签
                "arousal_raw_EmoAct": emo_act,
                "valence_raw_EmoVal": emo_val,
                "dominance_raw_EmoDom": emo_dom,

                # 归一化到 0-1
                "arousal_norm": normalize_1_to_5(emo_act),
                "valence_norm": normalize_1_to_5(emo_val),
                "dominance_norm": normalize_1_to_5(emo_dom),

                # 离散情绪概率或评分字段
                "frustrated": item.get("frustrated"),
                "angry": item.get("angry"),
                "sad": item.get("sad"),
                "disgust": item.get("disgust"),
                "excited": item.get("excited"),
                "fear": item.get("fear"),
                "neutral": item.get("neutral"),
                "surprise": item.get("surprise"),
                "happy": item.get("happy"),

                # Hugging Face 版本中已有的声学统计特征
                "speaking_rate": item.get("speaking_rate"),
                "pitch_mean": item.get("pitch_mean"),
                "pitch_std": item.get("pitch_std"),
                "rms": item.get("rms"),
                "relative_db": item.get("relative_db"),

                # 音频信息
                "sampling_rate": sampling_rate,
                "duration_sec": duration_sec,
                "channels": channels,
            }

            rows.append(row)

        except Exception as e:
            skipped += 1
            print(f"\n[Warning] Skip sample {idx}, reason: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("Export finished.")
    print("Saved wav directory:")
    print(WAV_DIR)
    print("Saved manifest:")
    print(MANIFEST_PATH)
    print("Exported samples:", len(df))
    print("Skipped samples:", skipped)
    print("=" * 70)

    summary_lines = []
    summary_lines.append("IEMOCAP Hugging Face Export Summary")
    summary_lines.append("=" * 60)
    summary_lines.append(f"Dataset name: {DATASET_NAME}")
    summary_lines.append(f"Total exported samples: {len(df)}")
    summary_lines.append(f"Skipped samples: {skipped}")
    summary_lines.append(f"Wav directory: {WAV_DIR}")
    summary_lines.append(f"Manifest path: {MANIFEST_PATH}")
    summary_lines.append("")

    if len(df) > 0:
        summary_lines.append("Duration statistics:")
        summary_lines.append(str(df["duration_sec"].describe()))
        summary_lines.append("")

        summary_lines.append("Emotion counts:")
        summary_lines.append(str(df["major_emotion"].value_counts()))
        summary_lines.append("")

        label_cols = [
            "arousal_raw_EmoAct",
            "valence_raw_EmoVal",
            "dominance_raw_EmoDom",
            "arousal_norm",
            "valence_norm",
            "dominance_norm",
        ]

        summary_lines.append("Label statistics:")
        summary_lines.append(str(df[label_cols].describe()))
        summary_lines.append("")

        summary_lines.append("First 5 rows:")
        summary_lines.append(str(df.head()))

    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\nSaved summary:")
    print(SUMMARY_PATH)

    print("\nPreview:")
    print(df.head())

    print("\nDone.")


if __name__ == "__main__":
    main()