# Movie Rating Prediction using IMDb

End-to-end machine learning project to predict IMDb movie ratings from metadata.

## Features
- Data ingestion from a CSV with common IMDb-like fields.
- Automatic preprocessing for text + categorical + numeric features.
- Model training with cross-validation and holdout evaluation.
- Saved pipeline artifact for easy reuse.
- CLI prediction tool for single movie records.

## Project structure
- `src/data.py` – data loading and validation
- `src/features.py` – preprocessing and feature pipeline
- `src/train.py` – training + evaluation + artifact saving
- `src/predict.py` – inference from saved model
- `src/config.py` – centralized settings
- `requirements.txt` – dependencies

## Expected columns
Required target column:
- `imdb_rating`

Supported feature columns (all optional except target):
- Numeric: `release_year`, `runtime_minutes`, `votes`, `budget_millions`
- Categorical: `genre`, `certificate`, `language`, `country`, `director`
- Text: `title`, `description`, `cast`

The training script will use whatever supported columns are present.

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train
```bash
python -m src.train --data data/movies.csv --model-out artifacts/imdb_rating_model.joblib
```

## Predict
```bash
python -m src.predict \
  --model artifacts/imdb_rating_model.joblib \
  --json '{"title":"Inception","genre":"Action, Sci-Fi","runtime_minutes":148,"votes":2100000,"director":"Christopher Nolan","description":"A thief enters dreams.","release_year":2010}'
```

## Metrics
The training command prints:
- Cross-validation RMSE (mean ± std)
- Holdout RMSE
- Holdout MAE
- Holdout R²

## Notes
- This is a regression problem.
- Ratings are clipped to the IMDb range `[1.0, 10.0]` at inference time.
