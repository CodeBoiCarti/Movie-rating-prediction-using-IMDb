from __future__ import annotations

import pandas as pd

from .config import TrainingConfig


class DataValidationError(ValueError):
    """Raised when input data is missing required information."""


def load_dataset(path: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    return pd.read_csv(path)


def validate_dataset(df: pd.DataFrame, config: TrainingConfig) -> None:
    """Validate that the target exists and is usable."""
    if config.target_column not in df.columns:
        raise DataValidationError(
            f"Missing required target column: {config.target_column}"
        )

    non_null_target = df[config.target_column].dropna()
    if non_null_target.empty:
        raise DataValidationError("Target column has no non-null values.")


def available_feature_columns(df: pd.DataFrame, config: TrainingConfig) -> dict[str, list[str]]:
    """Return supported columns that are present in a dataframe."""
    numeric = [c for c in config.numeric_features if c in df.columns]
    categorical = [c for c in config.categorical_features if c in df.columns]
    text = [c for c in config.text_features if c in df.columns]

    if not (numeric or categorical or text):
        raise DataValidationError(
            "No supported feature columns found in dataset. "
            "Add at least one supported numeric/categorical/text feature."
        )

    return {"numeric": numeric, "categorical": categorical, "text": text}
