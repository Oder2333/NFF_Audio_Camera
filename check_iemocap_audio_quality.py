from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm


PROJECT_ROOT = Path(r"E:\NFF_Audio_Feature")
EXPORT_ROOT = PROJECT_ROOT / "data" / "IEMOCAP_HF_export"
WAV_DIR = EXPORT_ROOT / "wavs"
MANIFEST_PATH = EXPORT_ROOT / "iemocap_manifest.csv"

CHECK_CSV_PATH = EXPORT_ROOT / "audio_quality_check.csv"
SUMMARY_PATH = EXPORT_ROOT / "audio_quality_summary.txt"
PREVIEW_DIR = EXPORT_ROOT / "preview_samples"


def analyze_wav(wav_path: Path):
    result = {
        "path": str(wav_path),
        "exists": wav_path.exists(),
        "file_size_bytes": None,
        "read_ok": False,
        "sampling_rate": None,
        "channels": None,
        "duration_sec": None,
        "num_samples": None,
        "rms": None,
        "max_abs": None,
        "is_probably_empty": None,
        "is_probably_silent": None,
        "error": "",
    }

    if not wav_path.exists():
        result["error"] = "file_not_found"
        result["is_probably_empty"] = True
        result["is_probably_silent"] = True
        return result

    result["file_size_bytes"] = wav_path.stat().st_size

    if result["file_size_bytes"] <= 100:
        result["is_probably_empty"] = True
        result["is_probably_silent"] = True
        result["error"] = "file_too_small"
        return result

    try:
        info = sf.info(str(wav_path))
        result["sampling_rate"] = info.samplerate
        result["channels"] = info.channels
        result["duration_sec"] = info.duration
        result["num_samples"] = info.frames

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)

        if audio.size == 0:
            result["error"] = "zero_samples"
            result["is_probably_empty"] = True
            result["is_probably_silent"] = True
            return result

        rms = float(np.sqrt(np.mean(np.square(audio))))
        max_abs = float(np.max(np.abs(audio)))

        result["rms"] = rms
        result["max_abs"] = max_abs
        result["read_ok"] = True

        # 判断规则：
        # 1. 时长小于 0.1 秒，基本不可用
        # 2. rms 极低，可能是静音
        # 3. max_abs 极低，几乎没有有效波形
        result["is_probably_empty"] = result["duration_sec"] < 0.1
        result["is_probably_silent"] = (rms < 1e-5) or (max_abs < 1e-4)

        return result

    except Exception as e:
        result["error"] = str(e)
        result["is_probably_empty"] = True
        result["is_probably_silent"] = True
        return result


def main():
    print("=" * 70)
    print("Checking exported IEMOCAP audio files")
    print("=" * 70)

    if not WAV_DIR.exists():
        raise FileNotFoundError(f"WAV directory not found: {WAV_DIR}")

    wav_files = sorted(WAV_DIR.glob("*.wav"))

    print("WAV directory:", WAV_DIR)
    print("Number of wav files:", len(wav_files))

    if len(wav_files) == 0:
        raise RuntimeError("No wav files found.")

    rows = []

    for wav_path in tqdm(wav_files, desc="Checking wav files"):
        rows.append(analyze_wav(wav_path))

    df = pd.DataFrame(rows)
    df.to_csv(CHECK_CSV_PATH, index=False, encoding="utf-8-sig")

    ok_df = df[
        (df["read_ok"] == True)
        & (df["is_probably_empty"] == False)
        & (df["is_probably_silent"] == False)
    ].copy()

    bad_df = df[
        (df["read_ok"] == False)
        | (df["is_probably_empty"] == True)
        | (df["is_probably_silent"] == True)
    ].copy()

    print("\nCheck finished.")
    print("Readable and non-silent files:", len(ok_df))
    print("Problematic files:", len(bad_df))
    print("Saved detailed check CSV:", CHECK_CSV_PATH)

    # 复制一些可用样本，方便你直接双击试听
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    preview_df = ok_df.sort_values("duration_sec", ascending=False).head(20)

    for i, row in enumerate(preview_df.itertuples(index=False)):
        src = Path(row.path)
        dst = PREVIEW_DIR / f"preview_{i:02d}_{src.name}"
        shutil.copyfile(src, dst)

    print("Saved preview samples:", PREVIEW_DIR)

    summary_lines = []
    summary_lines.append("IEMOCAP exported audio quality summary")
    summary_lines.append("=" * 60)
    summary_lines.append(f"WAV directory: {WAV_DIR}")
    summary_lines.append(f"Total wav files: {len(df)}")
    summary_lines.append(f"Readable and non-silent files: {len(ok_df)}")
    summary_lines.append(f"Problematic files: {len(bad_df)}")
    summary_lines.append("")

    summary_lines.append("Duration statistics:")
    summary_lines.append(str(df["duration_sec"].describe()))
    summary_lines.append("")

    summary_lines.append("RMS statistics:")
    summary_lines.append(str(df["rms"].describe()))
    summary_lines.append("")

    summary_lines.append("Max abs statistics:")
    summary_lines.append(str(df["max_abs"].describe()))
    summary_lines.append("")

    summary_lines.append("Sampling rate counts:")
    summary_lines.append(str(df["sampling_rate"].value_counts(dropna=False)))
    summary_lines.append("")

    summary_lines.append("Channel counts:")
    summary_lines.append(str(df["channels"].value_counts(dropna=False)))
    summary_lines.append("")

    summary_lines.append("First 20 problematic files:")
    if len(bad_df) > 0:
        summary_lines.append(str(bad_df.head(20)[[
            "path",
            "file_size_bytes",
            "duration_sec",
            "rms",
            "max_abs",
            "error",
        ]]))
    else:
        summary_lines.append("None")

    SUMMARY_PATH.write_text("\n".join(summary_lines), encoding="utf-8")

    print("Saved summary:", SUMMARY_PATH)
    print("\nPreview of usable files:")
    print(ok_df.head())

    print("\nDone.")


if __name__ == "__main__":
    main()