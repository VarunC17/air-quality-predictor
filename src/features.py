"""Build model features, split by date and score the same-as-yesterday baseline."""

from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DAILY_CSV = ROOT / "data" / "processed" / "pm25_daily.csv"
BASELINE_CSV = ROOT / "reports" / "baseline_metrics.csv"
SPLIT_DATE = pd.Timestamp("2025-12-01")

FEATURE_COLUMNS = ["city", "lag_1", "lag_2", "lag_3", "lag_7", "rolling_7", "month", "dayofweek"]


def load_daily(path):
    """Read the daily table, sorted by city and day, and require consecutive days."""
    daily = pd.read_csv(path, parse_dates=["day"])
    daily = daily.sort_values(["city", "day"]).reset_index(drop=True)
    step = daily.groupby("city")["day"].diff().dropna()
    if (step != pd.Timedelta(days=1)).any():
        raise ValueError("Missing days found in the daily data")
    return daily


def previous_7_mean(series):
    """Mean of the seven values before each position."""
    return series.shift(1).rolling(7).mean()


def add_features(table):
    """Add lag, rolling and calendar columns to a table with city, day and target."""
    grouped = table.groupby("city")["target"]
    table["lag_1"] = grouped.shift(1)
    table["lag_2"] = grouped.shift(2)
    table["lag_3"] = grouped.shift(3)
    table["lag_7"] = grouped.shift(7)
    table["rolling_7"] = grouped.transform(previous_7_mean)
    table["month"] = table["day"].dt.month
    table["dayofweek"] = table["day"].dt.day_of_week
    return table


def build_features(daily):
    """Return one row per city and day, with features that only use earlier days."""
    table = daily.rename(columns={"pm25": "target"}).drop(columns=["valid_hours"])
    table = add_features(table)
    return table.dropna().reset_index(drop=True)


def split_by_date(features, split_date):
    """Return train rows before split_date and test rows from split_date on."""
    train = features[features["day"] < split_date]
    test = features[features["day"] >= split_date]
    return train, test


def baseline_metrics(test):
    """Return the MAE of predicting yesterday's value, per city and overall."""
    query = """
        SELECT city, ROUND(AVG(ABS(target - lag_1)), 2) AS mae, COUNT(*) AS days
        FROM test
        GROUP BY city
        UNION ALL
        SELECT 'Overall', ROUND(AVG(ABS(target - lag_1)), 2), COUNT(*)
        FROM test
        ORDER BY city
    """
    return duckdb.sql(query).df()


def main():
    daily = load_daily(DAILY_CSV)
    features = build_features(daily)
    train, test = split_by_date(features, SPLIT_DATE)
    metrics = baseline_metrics(test)

    BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(BASELINE_CSV, index=False)

    print(f"Features: {len(features)} rows")
    print(f"Train: {len(train)} rows ({train['day'].min().date()} to {train['day'].max().date()})")
    print(f"Test: {len(test)} rows ({test['day'].min().date()} to {test['day'].max().date()})")
    print("Baseline MAE (same as yesterday):")
    print(metrics.to_string(index=False))
    print(f"Saved {BASELINE_CSV}")


if __name__ == "__main__":
    main()

    