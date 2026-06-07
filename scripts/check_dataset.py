from pathlib import Path
from collections import Counter

RAW_DIR = Path("data/raw/Emotions")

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
    if not RAW_DIR.exists():
        print(f"Error: folder not found: {RAW_DIR}")
        return

    total_counter = Counter()
    dataset_counter = Counter()
    audio_type_counter = Counter()

    print("Checking dataset folder:")
    print(RAW_DIR.resolve())
    print()

    for folder_name, label_name in class_folders.items():
        class_dir = RAW_DIR / folder_name

        if not class_dir.exists():
            print(f"[Missing] {class_dir}")
            continue

        wav_files = list(class_dir.rglob("*.wav"))

        print(f"{label_name}: {len(wav_files)} wav files")

        total_counter[label_name] += len(wav_files)

        for wav_path in wav_files:
            dataset, audio_type = identify_dataset_and_type(wav_path)
            dataset_counter[dataset] += 1
            audio_type_counter[audio_type] += 1

    print("\nClass counts:")
    for label, count in total_counter.items():
        print(f"{label}: {count}")

    print("\nDataset source counts:")
    for dataset, count in dataset_counter.items():
        print(f"{dataset}: {count}")

    print("\nAudio type counts:")
    for audio_type, count in audio_type_counter.items():
        print(f"{audio_type}: {count}")


if __name__ == "__main__":
    main()