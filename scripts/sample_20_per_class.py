from pathlib import Path
import pandas as pd

INPUT_CSV = Path("data/processed/speech_only_manifest.csv")
OUTPUT_CSV = Path("data/processed/demo_20_per_class_manifest.csv")

SAMPLES_PER_CLASS = 20
RANDOM_SEED = 42


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    print("Input file:")
    print(INPUT_CSV)
    print()

    print("Original class counts:")
    print(df["label"].value_counts())
    print()

    subsets = []

    for label in sorted(df["label"].unique()):
        class_df = df[df["label"] == label]

        if len(class_df) < SAMPLES_PER_CLASS:
            raise ValueError(
                f"Class {label} has only {len(class_df)} samples, "
                f"but {SAMPLES_PER_CLASS} are required."
            )

        sampled_df = class_df.sample(
            n=SAMPLES_PER_CLASS,
            random_state=RANDOM_SEED
        )

        subsets.append(sampled_df)

    sampled_all = pd.concat(subsets, ignore_index=True)

    sampled_all = sampled_all.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    sampled_all.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print("Saved sampled manifest to:")
    print(OUTPUT_CSV)
    print()

    print("Sampled class counts:")
    print(sampled_all["label"].value_counts())
    print()

    print("Sampled dataset source counts:")
    print(sampled_all["dataset"].value_counts())
    print()

    print("Sampled audio type counts:")
    print(sampled_all["audio_type"].value_counts())
    print()

    print("Total sampled files:")
    print(len(sampled_all))


if __name__ == "__main__":
    main()