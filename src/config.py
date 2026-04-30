from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrainingConfig:
    target_column: str = "imdb_rating"
    numeric_features: list[str] = field(
        default_factory=lambda: [
            "release_year",
            "runtime_minutes",
            "votes",
            "budget_millions",
        ]
    )
    categorical_features: list[str] = field(
        default_factory=lambda: [
            "genre",
            "certificate",
            "language",
            "country",
            "director",
        ]
    )
    text_features: list[str] = field(
        default_factory=lambda: [
            "title",
            "description",
            "cast",
        ]
    )
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
