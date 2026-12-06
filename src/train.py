"""Train the LightGBM model, compare it with the baseline and track runs in MLflow."""

from pathlib import Path

import duckdb
import lightgbm as lgb
import mlflow
from sklearn.metrics import mean_absolute_error

from features import DAILY_CSV, SPLIT_DATE, build_features, load_daily, split_by_date
from model_inputs import prepare_x

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "pm25_lgbm.txt"
METRICS_CSV = ROOT / "reports" / "model_metrics.csv"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "pm25-forecast"

PARAMS = {
    "objective": "regression_l1",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "random_state": 42,
    "verbose": -1,
}


def train_model(x_train, y_train):
    """Fit a LightGBM regressor with the fixed parameters."""
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(x_train, y_train)
    return model


def compare_with_baseline(test, predictions):
    """Return MAE per city and overall for the baseline and the model."""
    scored = test[["city", "target", "lag_1"]].copy()
    scored["prediction"] = predictions
    query = """
        SELECT city,
               ROUND(AVG(ABS(target - lag_1)), 2) AS baseline_mae,
               ROUND(AVG(ABS(target - prediction)), 2) AS model_mae,
               COUNT(*) AS days
        FROM scored
        GROUP BY city
        UNION ALL
        SELECT 'Overall',
               ROUND(AVG(ABS(target - lag_1)), 2),
               ROUND(AVG(ABS(target - prediction)), 2),
               COUNT(*)
        FROM scored
        ORDER BY city
    """
    comparison = duckdb.sql(query).df()
    gain = comparison["baseline_mae"] - comparison["model_mae"]
    comparison["improvement_pct"] = (gain / comparison["baseline_mae"] * 100).round(1)
    return comparison


def log_scores(comparison, column):
    """Log one MAE metric per city from the chosen column."""
    for city, mae in zip(comparison["city"], comparison[column]):
        mlflow.log_metric(f"test_mae_{city.lower()}", mae)


def main():
    daily = load_daily(DAILY_CSV)
    features = build_features(daily)
    train, test = split_by_date(features, SPLIT_DATE)

    model = train_model(prepare_x(train), train["target"])
    predictions = model.predict(prepare_x(test))
    comparison = compare_with_baseline(test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_PATH))
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(METRICS_CSV, index=False)

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="baseline"):
        mlflow.log_param("model", "same as yesterday")
        log_scores(comparison, "baseline_mae")
    with mlflow.start_run(run_name="lightgbm"):
        mlflow.log_params(PARAMS)
        mlflow.log_param("train_rows", len(train))
        mlflow.log_param("test_rows", len(test))
        log_scores(comparison, "model_mae")
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_artifact(str(METRICS_CSV))

    baseline_mae = mean_absolute_error(test["target"], test["lag_1"])
    model_mae = mean_absolute_error(test["target"], predictions)
    if model_mae < baseline_mae:
        verdict = "beats"
    else:
        verdict = "does not beat"

    print(f"Train: {len(train)} rows, test: {len(test)} rows")
    print("Test MAE by city (lower is better):")
    print(comparison.to_string(index=False))
    print(f"Overall: model {model_mae:.2f} vs baseline {baseline_mae:.2f}, so the model {verdict} the baseline")
    print(f"Saved {MODEL_PATH}")
    print(f"Saved {METRICS_CSV}")


if __name__ == "__main__":
    main()
