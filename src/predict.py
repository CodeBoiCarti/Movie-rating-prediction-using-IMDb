from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd


def predict(model_path: str, record: dict) -> float:
    payload = joblib.load(model_path)
    model = payload["model"]
    feature_columns = payload["feature_columns"]

    df = pd.DataFrame([record])
    for col in feature_columns:
        if col not in df.columns:
            df[col] = None

    df = df[feature_columns]
    pred = float(model.predict(df)[0])
    return max(1.0, min(10.0, pred))


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict IMDb rating for a movie record.")
    parser.add_argument("--model", required=True, help="Path to .joblib model artifact")
    parser.add_argument("--json", required=True, help="JSON object for one movie record")
    args = parser.parse_args()

    record = json.loads(args.json)
    rating = predict(args.model, record)
    print(f"Predicted IMDb rating: {rating:.2f}")


if __name__ == "__main__":
    main()
