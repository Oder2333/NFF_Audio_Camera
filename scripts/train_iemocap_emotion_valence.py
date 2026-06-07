from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from av_manual_features import extract_manual_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "IEMOCAP_HF_export" / "iemocap_manifest.csv"
PREVIOUS_FEATURE_CSV = ROOT / "outputs" / "features" / "iemocap_av_manual_features_300_per_class.csv"
DEFAULT_FEATURE_CSV = ROOT / "outputs" / "features" / "iemocap_emotion_valence_manual_features.csv"
DEFAULT_MODEL_DIR = ROOT / "outputs" / "models" / "iemocap_emotion_valence"
DEFAULT_SPLIT_CSV = ROOT / "data" / "processed" / "iemocap_emotion_valence_manifest.csv"

NEGATIVE_EMOTIONS = ["angry", "sad"]
POSITIVE_EMOTIONS = ["happy", "neutral"]
SUPPORTED_EMOTIONS = NEGATIVE_EMOTIONS + POSITIVE_EMOTIONS


def make_emotion_valence_split(
    df: pd.DataFrame,
    samples_per_emotion: int,
    random_state: int,
) -> pd.DataFrame:
    usable = df[df["major_emotion"].isin(SUPPORTED_EMOTIONS)].copy()
    counts = usable["major_emotion"].value_counts()

    missing = [emotion for emotion in SUPPORTED_EMOTIONS if emotion not in counts]
    if missing:
        raise ValueError(f"Missing emotions in manifest: {missing}")

    if samples_per_emotion <= 0:
        samples_per_emotion = int(counts[SUPPORTED_EMOTIONS].min())

    too_small = counts[counts < samples_per_emotion]
    if not too_small.empty:
        raise ValueError(
            "Not enough samples for balanced emotion split: "
            + ", ".join(f"{emotion}={count}" for emotion, count in too_small.items())
        )

    subsets = []
    for emotion in SUPPORTED_EMOTIONS:
        sampled = usable[usable["major_emotion"] == emotion].sample(
            n=samples_per_emotion,
            random_state=random_state,
        )
        sampled["emotion_valence_binary"] = 1 if emotion in POSITIVE_EMOTIONS else 0
        sampled["emotion_valence_label"] = "positive" if emotion in POSITIVE_EMOTIONS else "negative"
        subsets.append(sampled)

    result = pd.concat(subsets, ignore_index=True)
    result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return result


def load_feature_cache(paths: set[str], feature_csv: Path, seed_cache_csv: Path | None) -> pd.DataFrame:
    cached_parts = []
    if feature_csv.exists():
        cached_parts.append(pd.read_csv(feature_csv))
    if seed_cache_csv and seed_cache_csv.exists():
        cached_parts.append(pd.read_csv(seed_cache_csv))

    if cached_parts:
        cache = pd.concat(cached_parts, ignore_index=True)
        cache = cache.drop_duplicates(subset=["path"], keep="first")
        cache = cache[cache["path"].astype(str).isin(paths)].copy()
    else:
        cache = pd.DataFrame()

    cached_paths = set(cache["path"].astype(str)) if not cache.empty else set()
    missing_paths = sorted(paths - cached_paths)

    rows = []
    for path in tqdm(missing_paths, desc="Extracting missing manual features"):
        try:
            rows.append({"path": path, **extract_manual_features(path)})
        except Exception as exc:
            print(f"Failed feature extraction: {path}")
            print(f"Reason: {exc}")

    if rows:
        new_features = pd.DataFrame(rows)
        feature_df = pd.concat([cache, new_features], ignore_index=True)
    else:
        feature_df = cache

    feature_df = feature_df.drop_duplicates(subset=["path"], keep="first")
    feature_df = feature_df[feature_df["path"].astype(str).isin(paths)].copy()
    feature_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(feature_csv, index=False, encoding="utf-8-sig")
    return feature_df


def make_models(random_state: int) -> dict[str, Pipeline | DummyClassifier]:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "linear_svm": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="linear", probability=True, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "rbf_svm": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_models(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int,
) -> tuple[list[dict], str]:
    X = train_df[feature_cols]
    y = train_df["emotion_valence_binary"].astype(int)
    groups = train_df["original_file"].str.extract(r"(Ses\d{2})", expand=False).fillna("unknown")

    models = make_models(random_state)
    scoring = {"acc": "accuracy", "bal_acc": "balanced_accuracy", "f1": "f1"}
    stratified_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    group_cv = GroupKFold(n_splits=5)

    results = []
    for name, model in models.items():
        stratified = cross_validate(model, X, y, cv=stratified_cv, scoring=scoring)
        grouped = cross_validate(model, X, y, cv=group_cv, groups=groups, scoring=scoring)
        results.append(
            {
                "model": name,
                "stratified_accuracy": float(np.mean(stratified["test_acc"])),
                "stratified_balanced_accuracy": float(np.mean(stratified["test_bal_acc"])),
                "stratified_f1": float(np.mean(stratified["test_f1"])),
                "group_session_accuracy": float(np.mean(grouped["test_acc"])),
                "group_session_balanced_accuracy": float(np.mean(grouped["test_bal_acc"])),
                "group_session_f1": float(np.mean(grouped["test_f1"])),
            }
        )

    best = max(results, key=lambda row: row["group_session_balanced_accuracy"])
    return results, best["model"]


def train_final_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    model_dir: Path,
    random_state: int,
) -> dict:
    X = train_df[feature_cols]
    y = train_df["emotion_valence_binary"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    model = make_models(random_state)[model_name]
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    report = classification_report(
        y_test,
        pred,
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, pred).tolist()
    accuracy = accuracy_score(y_test, pred)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "emotion_valence_best.joblib"
    bundle = {
        "target": "emotion_valence",
        "pipeline": model,
        "feature_names": feature_cols,
        "negative_name": "negative",
        "positive_name": "positive",
        "positive_class": 1,
        "label_protocol": {
            "positive": POSITIVE_EMOTIONS,
            "negative": NEGATIVE_EMOTIONS,
            "description": "Emotion-derived valence: happy/neutral are positive; angry/sad are negative.",
        },
    }
    joblib.dump(bundle, model_path)

    return {
        "final_model": model_name,
        "model_path": str(model_path),
        "holdout_accuracy": float(accuracy),
        "holdout_confusion_matrix": cm,
        "holdout_classification_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an emotion-label-derived valence model following the happy/neutral vs angry/sad protocol."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--samples-per-emotion", type=int, default=300)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--feature-csv", type=Path, default=DEFAULT_FEATURE_CSV)
    parser.add_argument("--seed-feature-csv", type=Path, default=PREVIOUS_FEATURE_CSV)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    df = pd.read_csv(args.manifest)
    sampled = make_emotion_valence_split(df, args.samples_per_emotion, args.random_state)
    args.split_csv.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(args.split_csv, index=False, encoding="utf-8-sig")

    paths = set(sampled["path"].astype(str))
    feature_df = load_feature_cache(paths, args.feature_csv, args.seed_feature_csv)
    train_df = sampled[
        ["path", "original_file", "major_emotion", "emotion_valence_binary", "emotion_valence_label"]
    ].merge(feature_df, on="path", how="inner")

    feature_cols = [
        col
        for col in feature_df.columns
        if col not in {"path", "duration_sec"} and pd.api.types.is_numeric_dtype(feature_df[col])
    ]
    if not feature_cols:
        raise ValueError("No numeric manual features found.")

    eval_results, best_model = evaluate_models(train_df, feature_cols, args.random_state)
    final_result = train_final_model(train_df, feature_cols, best_model, args.model_dir, args.random_state)

    training_report = {
        "label_protocol": {
            "positive": POSITIVE_EMOTIONS,
            "negative": NEGATIVE_EMOTIONS,
            "description": "Emotion-derived valence following the timbre-valence paper protocol.",
        },
        "samples_per_emotion_requested": args.samples_per_emotion,
        "sample_counts_by_emotion": sampled["major_emotion"].value_counts().to_dict(),
        "sample_counts_by_valence": sampled["emotion_valence_label"].value_counts().to_dict(),
        "split_csv": str(args.split_csv),
        "feature_csv": str(args.feature_csv),
        "feature_count": len(feature_cols),
        "evaluation": eval_results,
        "best_by_group_session_balanced_accuracy": best_model,
        "final": final_result,
    }

    report_path = args.model_dir / "training_report.json"
    report_path.write_text(json.dumps(training_report, indent=2), encoding="utf-8")

    print()
    print("Emotion-derived valence training finished.")
    print(f"Split CSV: {args.split_csv}")
    print(f"Feature CSV: {args.feature_csv}")
    print(f"Report: {report_path}")
    print(f"Best model: {best_model}")
    for row in eval_results:
        print(
            f"{row['model']}: stratified_acc={row['stratified_accuracy']:.3f}, "
            f"group_session_acc={row['group_session_accuracy']:.3f}, "
            f"group_session_bal_acc={row['group_session_balanced_accuracy']:.3f}"
        )
    print(
        f"Final holdout accuracy={final_result['holdout_accuracy']:.3f}, "
        f"model={final_result['model_path']}"
    )


if __name__ == "__main__":
    main()
