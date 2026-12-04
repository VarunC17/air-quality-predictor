"""Aggregate hourly PM2.5 readings into one average per city and day."""

from pathlib import Path

import duckdb

from fetch_data import last_complete_day

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "pm25_hourly.csv"
DAILY_CSV = ROOT / "data" / "processed" / "pm25_daily.csv"
MIN_VALID_HOURS = 18


def build_daily(end_date):
    """Return the daily mean PM2.5 per city for complete days up to end_date."""
    query = f"""
        SELECT city,
               CAST(time AS DATE) AS day,
               ROUND(AVG(pm2_5), 2) AS pm25,
               COUNT(pm2_5) AS valid_hours
        FROM read_csv_auto('{RAW_CSV.as_posix()}')
        WHERE CAST(time AS DATE) <= DATE '{end_date}'
        GROUP BY city, day
        HAVING COUNT(pm2_5) >= {MIN_VALID_HOURS}
        ORDER BY city, day
    """
    return duckdb.sql(query).df()


def summarize(path):
    """Return day counts, date range and missing days per city."""
    query = f"""
        SELECT city,
               COUNT(*) AS days,
               MIN(day) AS first_day,
               MAX(day) AS last_day,
               date_diff('day', MIN(day), MAX(day)) + 1 - COUNT(*) AS missing_days
        FROM read_csv_auto('{path.as_posix()}')
        GROUP BY city
        ORDER BY city
    """
    return duckdb.sql(query).df()


def main():
    end_date = last_complete_day()
    daily = build_daily(end_date)
    DAILY_CSV.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_CSV, index=False)
    print(f"Saved {len(daily)} rows to {DAILY_CSV}")
    print(summarize(DAILY_CSV).to_string(index=False))


if __name__ == "__main__":
    main()

    