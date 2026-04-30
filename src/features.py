from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def _to_text_1d(x):
    return x.squeeze(axis=1).fillna("").astype(str).values


def build_preprocessor(feature_map: dict[str, list[str]]) -> ColumnTransformer:
    numeric_features = feature_map["numeric"]
    categorical_features = feature_map["categorical"]
    text_features = feature_map["text"]

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    for col in text_features:
        text_pipeline = Pipeline(
            steps=[
                ("flatten", FunctionTransformer(_to_text_1d, validate=False)),
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=10000,
                        strip_accents="unicode",
                    ),
                ),
            ]
        )
        transformers.append((f"txt_{col}", text_pipeline, [col]))

    return ColumnTransformer(transformers=transformers, remainder="drop")
