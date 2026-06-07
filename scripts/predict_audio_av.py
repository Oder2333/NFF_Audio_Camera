from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from av_manual_features import extract_manual_features


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "outputs" / "models" / "iemocap_manual_av"


def explain_linear_svm(bundle: dict, feature_row: pd.DataFrame, top_k: int) -> tuple[list[dict], list[dict]]:
    pipeline = bundle["pipeline"]
    feature_names = bundle["feature_names"]
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps.get("scaler")
    estimator = pipeline.steps[-1][1]

    if scaler is None or not hasattr(estimator, "coef_"):
        return [], []

    x_imp = imputer.transform(feature_row[feature_names])
    x_scaled = scaler.transform(x_imp)
    contributions = x_scaled[0] * estimator.coef_[0]

    contribution_df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": feature_row[feature_names].iloc[0].to_numpy(dtype=float),
            "contribution_to_positive": contributions,
        }
    )
    toward_positive = (
        contribution_df.sort_values("contribution_to_positive", ascending=False)
        .head(top_k)
        .to_dict(orient="records")
    )
    toward_negative = (
        contribution_df.sort_values("contribution_to_positive", ascending=True)
        .head(top_k)
        .to_dict(orient="records")
    )
    return toward_positive, toward_negative


def predict_one(model_path: Path, feature_row: pd.DataFrame, top_k: int) -> dict:
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    feature_names = bundle["feature_names"]
    X = feature_row[feature_names]

    pred_binary = int(pipeline.predict(X)[0])
    proba = pipeline.predict_proba(X)[0]
    estimator = pipeline.steps[-1][1]
    classes = list(estimator.classes_)
    prob_by_class = {int(cls): float(prob) for cls, prob in zip(classes, proba)}
    label = bundle["positive_name"] if pred_binary == 1 else bundle["negative_name"]

    toward_positive, toward_negative = explain_linear_svm(bundle, feature_row, top_k)

    return {
        "target": bundle["target"],
        "prediction": label,
        "positive_name": bundle["positive_name"],
        "negative_name": bundle["negative_name"],
        "positive_probability": prob_by_class.get(1, np.nan),
        "negative_probability": prob_by_class.get(0, np.nan),
        "top_push_positive": toward_positive,
        "top_push_negative": toward_negative,
    }


def print_explanation(result: dict) -> None:
    print()
    print(f"{result['target'].upper()}: {result['prediction']}")
    print(
        f"  P({result['positive_name']})={result['positive_probability']:.3f}, "
        f"P({result['negative_name']})={result['negative_probability']:.3f}"
    )

    print(f"  Main features pushing toward {result['positive_name']}:")
    if result["top_push_positive"]:
        for item in result["top_push_positive"]:
            print(
                f"    {item['feature']}: value={item['value']:.6g}, "
                f"contribution={item['contribution_to_positive']:.4f}"
            )
    else:
        print("    Nonlinear model: signed per-feature contributions are not available.")

    print(f"  Main features pushing toward {result['negative_name']}:")
    if result["top_push_negative"]:
        for item in result["top_push_negative"]:
            print(
                f"    {item['feature']}: value={item['value']:.6g}, "
                f"contribution={item['contribution_to_positive']:.4f}"
            )
    else:
        print("    Nonlinear model: signed per-feature contributions are not available.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict rough arousal and valence for one audio file using manual features."
    )
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--emotion-valence-model",
        type=Path,
        default=None,
        help="Optional emotion-derived valence model trained from happy/neutral vs angry/sad labels.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if not args.audio.exists():
        raise FileNotFoundError(f"Audio not found: {args.audio}")

    model_paths = [
        args.model_dir / "arousal_linear_svm.joblib",
        args.model_dir / "valence_linear_svm.joblib",
    ]
    if args.emotion_valence_model is not None:
        model_paths[1] = args.emotion_valence_model
    for model_path in model_paths:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

    features = extract_manual_features(args.audio)
    feature_row = pd.DataFrame([{**features}])

    print(f"Audio: {args.audio}")
    print("Hand-crafted features used: F0/pitch, RMS energy, pauses/silence, ZCR, spectral shape, MFCC, mel summary, TEO, approximate jitter and shimmer.")

    for model_path in model_paths:
        result = predict_one(model_path, feature_row, args.top_k)
        print_explanation(result)


if __name__ == "__main__":
    main()
