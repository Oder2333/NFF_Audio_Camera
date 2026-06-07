from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from av_manual_features import extract_manual_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "IEMOCAP_HF_export" / "iemocap_manifest.csv"
DEFAULT_FEATURE_CSV = ROOT / "outputs" / "features" / "iemocap_av_manual_features_300_per_class.csv"
DEFAULT_MODEL_DIR = ROOT / "outputs" / "models" / "iemocap_manual_av"
DEFAULT_SPLIT_DIR = ROOT / "data" / "processed"

TARGETS = {
    "arousal": {
        "score_col": "arousal_norm",
        "negative_name": "low",
        "positive_name": "high",
        "manifest_name": "iemocap_arousal_300_per_class_manifest.csv",
        "model_name": "arousal_linear_svm.joblib",
    },
    "valence": {
        "score_col": "valence_norm",
        "negative_name": "negative",
        "positive_name": "positive",
        "manifest_name": "iemocap_valence_300_per_class_manifest.csv",
        "model_name": "valence_linear_svm.joblib",
    },
}


def make_balanced_split(
    df: pd.DataFrame,
    target: str,
    samples_per_class: int,
    threshold: float,
    random_state: int,
) -> pd.DataFrame:
    info = TARGETS[target]
    score_col = info["score_col"]
    usable = df[df[score_col].notna()].copy()
    low = usable[usable[score_col] < threshold].copy()
    high = usable[usable[score_col] > threshold].copy()

    if len(low) < samples_per_class or len(high) < samples_per_class:
        raise ValueError(
            f"{target} does not have enough samples around threshold {threshold}: "
            f"{info['negative_name']}={len(low)}, {info['positive_name']}={len(high)}"
        )

    low = low.sample(n=samples_per_class, random_state=random_state)
    high = high.sample(n=samples_per_class, random_state=random_state)
    low[f"{target}_binary"] = 0
    high[f"{target}_binary"] = 1
    low[f"{target}_label"] = info["negative_name"]
    high[f"{target}_label"] = info["positive_name"]

    sampled = pd.concat([low, high], ignore_index=True)
    sampled = sampled.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return sampled


def extract_feature_table(sampled_by_target: dict[str, pd.DataFrame], feature_csv: Path) -> pd.DataFrame:
    all_paths = sorted(
        {
            str(path)
            for sampled in sampled_by_target.values()
            for path in sampled["path"].astype(str)
        }
    )

    rows = []
    for path in tqdm(all_paths, desc="Extracting manual features"):
        try:
            features = extract_manual_features(path)
            rows.append({"path": path, **features})
        except Exception as exc:
            print(f"Failed feature extraction: {path}")
            print(f"Reason: {exc}")

    feature_df = pd.DataFrame(rows)
    feature_csv.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(feature_csv, index=False, encoding="utf-8-sig")
    return feature_df


def load_or_extract_features(
    sampled_by_target: dict[str, pd.DataFrame],
    feature_csv: Path,
    reuse_features: bool,
) -> pd.DataFrame:
    if reuse_features and feature_csv.exists():
        return pd.read_csv(feature_csv)
    return extract_feature_table(sampled_by_target, feature_csv)


def train_one_target(
    target: str,
    sampled: pd.DataFrame,
    feature_df: pd.DataFrame,
    model_dir: Path,
    random_state: int,
) -> dict:
    info = TARGETS[target]
    label_col = f"{target}_binary"
    name_col = f"{target}_label"

    train_df = sampled[["path", label_col, name_col]].merge(feature_df, on="path", how="inner")
    feature_cols = [
        col
        for col in train_df.columns
        if col not in {"path", label_col, name_col, "duration_sec"} and pd.api.types.is_numeric_dtype(train_df[col])
    ]

    if not feature_cols:
        raise ValueError(f"No numeric features available for {target}")

    X = train_df[feature_cols]
    y = train_df[label_col].astype(int)
    label_names = dict(zip(train_df[label_col].astype(int), train_df[name_col]))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="linear", probability=True, class_weight="balanced", random_state=random_state)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    report = classification_report(
        y_test,
        pred,
        target_names=[label_names[0], label_names[1]],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, pred).tolist()
    accuracy = accuracy_score(y_test, pred)

    svm = pipeline.named_steps["svm"]
    coef = svm.coef_[0]
    importance_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "coef_for_positive_class": coef,
            "abs_coef": np.abs(coef),
        }
    ).sort_values("abs_coef", ascending=False)

    model_dir.mkdir(parents=True, exist_ok=True)
    importance_path = model_dir / f"{target}_feature_weights.csv"
    importance_df.to_csv(importance_path, index=False, encoding="utf-8-sig")

    bundle = {
        "target": target,
        "pipeline": pipeline,
        "feature_names": feature_cols,
        "negative_name": label_names[0],
        "positive_name": label_names[1],
        "positive_class": 1,
        "feature_weight_csv": str(importance_path),
    }
    model_path = model_dir / info["model_name"]
    joblib.dump(bundle, model_path)

    return {
        "target": target,
        "model_path": str(model_path),
        "feature_weight_csv": str(importance_path),
        "samples": int(len(train_df)),
        "samples_per_class": train_df[name_col].value_counts().to_dict(),
        "test_accuracy": float(accuracy),
        "cv_accuracy_mean": float(np.mean(cv_scores)),
        "cv_accuracy_std": float(np.std(cv_scores)),
        "confusion_matrix": cm,
        "classification_report": report,
        "top_positive_weights": importance_df.sort_values("coef_for_positive_class", ascending=False)
        .head(10)[["feature", "coef_for_positive_class"]]
        .to_dict(orient="records"),
        "top_negative_weights": importance_df.sort_values("coef_for_positive_class", ascending=True)
        .head(10)[["feature", "coef_for_positive_class"]]
        .to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train interpretable manual-feature arousal and valence classifiers on IEMOCAP."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--feature-csv", type=Path, default=DEFAULT_FEATURE_CSV)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    df = pd.read_csv(args.manifest)
    sampled_by_target = {
        target: make_balanced_split(
            df=df,
            target=target,
            samples_per_class=args.samples_per_class,
            threshold=args.threshold,
            random_state=args.random_state,
        )
        for target in TARGETS
    }

    args.split_dir.mkdir(parents=True, exist_ok=True)
    for target, sampled in sampled_by_target.items():
        split_path = args.split_dir / TARGETS[target]["manifest_name"]
        sampled.to_csv(split_path, index=False, encoding="utf-8-sig")

    feature_df = load_or_extract_features(sampled_by_target, args.feature_csv, args.reuse_features)
    summaries = [
        train_one_target(target, sampled, feature_df, args.model_dir, args.random_state)
        for target, sampled in sampled_by_target.items()
    ]

    report = {
        "manifest": str(args.manifest),
        "samples_per_class_requested": args.samples_per_class,
        "threshold": args.threshold,
        "random_state": args.random_state,
        "feature_csv": str(args.feature_csv),
        "note": "Labels use score > threshold as the positive class and score < threshold as the negative class; exact-threshold samples are excluded.",
        "models": summaries,
    }
    report_path = args.model_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    print("Training finished.")
    print(f"Feature CSV: {args.feature_csv}")
    print(f"Report: {report_path}")
    for item in summaries:
        print(
            f"{item['target']}: test_accuracy={item['test_accuracy']:.3f}, "
            f"cv_accuracy={item['cv_accuracy_mean']:.3f}+/-{item['cv_accuracy_std']:.3f}, "
            f"model={item['model_path']}"
        )


if __name__ == "__main__":
    main()
