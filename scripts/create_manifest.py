from pathlib import Path
import csv
from collections import Counter

RAW_DIR = Path("data/raw/Emotions")
OUT_CSV = Path("data/processed/speech_only_manifest.csv")

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

class_folders = {
    "Angry": "Angry",
    "Happy": "Happy",
    "Sad": "Sad",
    "Neutral": "Neutral",
    "Fearful": "Fearful",
    "Disgusted": "Disgusted",
}


def identify_dataset_and_type(file_path: Path):
    name = file_path.stem

    dash_parts = name.split("-")
    under_parts = name.split("_")

    # RAVDESS: 03-01-05-01-01-01-01
    # 第二段：01 = speech, 02 = song
    if len(dash_parts) == 7 and all(p.isdigit() for p in dash_parts):
        if dash_parts[1] == "01":
            return "RAVDESS", "speech"
        elif dash_parts[1] == "02":
            return "RAVDESS", "song"
        else:
            return "RAVDESS", "unknown"

    # CREMA-D: 1001_DFA_ANG_XX
    if len(under_parts) == 4 and under_parts[0].isdigit():
        return "CREMA-D", "speech"

    # TESS: OAF_wash_angry / YAF_wash_angry
    if name.startswith("OAF_") or name.startswith("YAF_"):
        return "TESS", "speech"

    # SAVEE: a01 / d03 / n16 / sa05
    if name[:2] in ["sa", "su"]:
        return "SAVEE", "speech"

    if name[:1] in ["a", "d", "f", "h", "n"]:
        return "SAVEE", "speech"

    return "unknown", "unknown"


def main():
    rows = []

    for folder_name, label_name in class_folders.items():
        class_dir = RAW_DIR / folder_name

        if not class_dir.exists():
            print(f"Warning: folder not found: {class_dir}")
            continue

        wav_files = list(class_dir.rglob("*.wav"))
        print(f"{folder_name} -> {label_name}: found {len(wav_files)} wav files")

        for wav_path in wav_files:
            dataset, audio_type = identify_dataset_and_type(wav_path)

            # 只保留 speech，排除 RAVDESS song 和 unknown
            if audio_type != "speech":
                continue

            rows.append({
                "path": str(wav_path),
                "label": label_name,
                "dataset": dataset,
                "audio_type": audio_type,
            })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["path", "label", "dataset", "audio_type"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Saved manifest to:", OUT_CSV)
    print("Total speech files:", len(rows))

    print()
    print("Class counts:")
    print(Counter(row["label"] for row in rows))

    print()
    print("Dataset counts:")
    print(Counter(row["dataset"] for row in rows))


if __name__ == "__main__":
    main()
