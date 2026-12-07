"""Forecast the next day's PM2.5 for each city and store the forecasts."""

from pathlib import Path

import lightgbm as lgb
import pandas as pd

from features import DAILY_CSV, FEATURE_COLUMNS, add_features, load_daily
from fetch_data import last_complete_day
from model_inputs import CITIES, prepare_x

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "pm25_lgbm.txt"
PREDICTIONS_CSV = ROOT / "data" / "predictions" / "predictions.csv"


def build_next_day_features(daily):
    """Return one feature row per city for the day after the last complete day."""
    table = daily.rename(columns={"pm25": "target"}).drop(columns=["valid_hours"])
    last_day = table["day"].max()
    if (table.groupby("city")["day"].max() != last_day).any():
        raise ValueError("Cities do not share the same last day")

    next_day = last_day + pd.Timedelta(days=1)
    new_rows = pd.DataFrame({"city": CITIES, "day": next_day, "target": float("nan")})
    table = pd.concat([table, new_rows], ignore_index=True)
    table = table.sort_values(["city", "day"]).reset_index(drop=True)
    table = add_features(table)

    latest = table[table["day"] == next_day]
    if latest[FEATURE_COLUMNS].isna().sum().sum() > 0:
        raise ValueError("Missing feature values for the forecast day")
    return latest


def forecast(latest):
    """Predict PM2.5 for each row with the saved model."""
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    result = latest[["day", "city"]].copy()
    result["forecast_date"] = result["day"].dt.strftime("%Y-%m-%d")
    result["predicted_pm25"] = booster.predict(prepare_x(latest)).round(2)
    return result[["forecast_date", "city", "predicted_pm25"]].reset_index(drop=True)


def merge_history(old_rows, new_rows):
    """Combine old and new forecasts, keeping the newest row per date and city."""
    combined = pd.concat([old_rows, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["forecast_date", "city"], keep="last")
    return combined.sort_values(["forecast_date", "city"]).reset_index(drop=True)


def main():
    daily = load_daily(DAILY_CSV)
    expected = pd.Timestamp(last_complete_day())
    latest_day = daily["day"].max()
    if latest_day != expected:
        raise ValueError(f"Latest data is {latest_day.date()}, expected {expected.date()}")

    new_rows = forecast(build_next_day_features(daily))
    if PREDICTIONS_CSV.exists():
        history = merge_history(pd.read_csv(PREDICTIONS_CSV), new_rows)
    else:
        history = new_rows

    PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(PREDICTIONS_CSV, index=False)
    print(new_rows.to_string(index=False))
    print(f"Saved {len(history)} forecast rows to {PREDICTIONS_CSV}")


if __name__ == "__main__":
    main()
