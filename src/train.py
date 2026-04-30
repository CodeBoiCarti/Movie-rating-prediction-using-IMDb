from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .config import TrainingConfig
from .data import available_feature_columns, load_dataset, validate_dataset
from .features import build_preprocessor


def train(data_path: str, model_out: str) -> None:
    config = TrainingConfig()

    df = load_dataset(data_path)
    validate_dataset(df, config)
    feature_map = available_feature_columns(df, config)

    feature_cols = feature_map["numeric"] + feature_map["categorical"] + feature_map["text"]
    work_df = df[feature_cols + [config.target_column]].dropna(subset=[config.target_column]).copy()

    X = work_df[feature_cols]
    y = work_df[config.target_column].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_map)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=400,
                    max_depth=None,
                    min_samples_leaf=1,
                    random_state=config.random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = KFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    cv_rmse = np.sqrt(-cross_val_score(model, X_train, y_train, cv=cv, scoring="neg_mean_squared_error"))

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    out_path = Path(model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_cols,
            "target_column": config.target_column,
            "feature_map": feature_map,
            "metrics": {
                "cv_rmse_mean": float(np.mean(cv_rmse)),
                "cv_rmse_std": float(np.std(cv_rmse)),
                "holdout_rmse": float(rmse),
                "holdout_mae": float(mae),
                "holdout_r2": float(r2),
            },
        },
        out_path,
    )

    print("Training complete")
    print(f"Features used: {feature_cols}")
    print(f"CV RMSE: {np.mean(cv_rmse):.4f} ± {np.std(cv_rmse):.4f}")
    print(f"Holdout RMSE: {rmse:.4f}")
    print(f"Holdout MAE: {mae:.4f}")
    print(f"Holdout R2: {r2:.4f}")
    print(f"Saved model to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IMDb rating prediction model.")
    parser.add_argument("--data", required=True, help="Path to CSV training dataset")
    parser.add_argument("--model-out", default="artifacts/imdb_rating_model.joblib")
    args = parser.parse_args()

    train(data_path=args.data, model_out=args.model_out)


if __name__ == "__main__":
    main()
