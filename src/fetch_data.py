"""Download hourly PM2.5 history for five Indian cities from Open-Meteo."""

import csv
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
START_DATE = "2022-08-01"
IST = timezone(timedelta(hours=5, minutes=30))
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "pm25_hourly.csv"

CITIES = [
    {"name": "Delhi", "latitude": 28.61, "longitude": 77.21},
    {"name": "Mumbai", "latitude": 19.08, "longitude": 72.88},
    {"name": "Bengaluru", "latitude": 12.97, "longitude": 77.59},
    {"name": "Chennai", "latitude": 13.08, "longitude": 80.27},
    {"name": "Kolkata", "latitude": 22.57, "longitude": 88.36},
]


def last_complete_day():
    """Return yesterday's date in IST as YYYY-MM-DD."""
    today = datetime.now(IST).date()
    return (today - timedelta(days=1)).isoformat()


def make_rows(city_name, times, values):
    """Pair each timestamp with its PM2.5 value."""
    rows = []
    for time_value, value in zip(times, values):
        rows.append({"city": city_name, "time": time_value, "pm2_5": value})
    return rows


def get_with_retry(params, attempts=3, wait=30):
    """Call the API, retrying with a growing pause, and raise if every attempt fails."""
    for attempt in range(1, attempts + 1):
        response = requests.get(API_URL, params=params, timeout=120)
        if response.status_code == 200:
            return response
        print(f"Attempt {attempt} failed with status {response.status_code}")
        if attempt < attempts:
            time.sleep(wait * attempt)
    print(response.text)
    response.raise_for_status()


def fetch_city(city, start_date, end_date):
    """Fetch hourly PM2.5 for one city, keeping only complete days."""
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "hourly": "pm2_5",
        "timezone": "Asia/Kolkata",
        "start_date": start_date,
        "end_date": end_date,
    }
    response = get_with_retry(params)
    hourly = response.json()["hourly"]
    rows = make_rows(city["name"], hourly["time"], hourly["pm2_5"])

    complete_rows = []
    for row in rows:
        if row["time"][:10] <= end_date:
            complete_rows.append(row)
    return complete_rows


def write_csv(rows, path):
    """Write rows to a CSV file, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["city", "time", "pm2_5"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    end_date = last_complete_day()
    all_rows = []
    for city in CITIES:
        rows = fetch_city(city, START_DATE, end_date)
        missing = 0
        for row in rows:
            if row["pm2_5"] is None:
                missing += 1
        print(f"{city['name']}: {len(rows)} rows, {missing} missing, last time {rows[-1]['time']}")
        all_rows.extend(rows)
    write_csv(all_rows, OUTPUT_PATH)
    print(f"Saved {len(all_rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

