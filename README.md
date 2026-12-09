# India PM2.5 Forecast

Next-day forecasts of daily average PM2.5 for Delhi, Mumbai, Bengaluru, Chennai and Kolkata. A scheduled GitHub Actions workflow refreshes the data and forecasts, and a Streamlit dashboard publishes them.

**Live dashboard:** https://india-pm25-forecast.streamlit.app/

## What it does

- Downloads hourly PM2.5 history from the Open-Meteo Air Quality API.
- Builds a daily table, keeping only complete days, and queries it with DuckDB.
- Trains a LightGBM model on lagged PM2.5 values and calendar features.
- Forecasts the next day for each city and stores the forecasts in the repository.
- Shows the results in a dashboard with a 90-day history per city.

## Results

Evaluated on a date-based holdout that starts on 1 December 2025. Metric: mean absolute error (MAE) in µg/m³, lower is better.

| Model | Overall MAE |
| --- | --- |
| Previous-day baseline | 9.41 |
| LightGBM | 9.01 |

The model lowers the overall error by about 4.3% compared with repeating yesterday's value. The gain is modest and differs by city; for Kolkata it is only about 1.0%. Per-city scores are in [`reports/model_metrics.csv`](reports/model_metrics.csv) and on the dashboard. Decisions and details are in [`docs/project-log.md`](docs/project-log.md).

## How it works

1. `src/fetch_data.py` downloads hourly data and writes `data/raw/pm25_hourly.csv`.
2. `src/prepare_data.py` builds daily means with DuckDB and writes `data/processed/pm25_daily.csv`.
3. `src/features.py` creates the features, splits train and test by date and scores the baseline.
4. `src/train.py` trains LightGBM, logs runs to MLflow and saves `models/pm25_lgbm.txt`.
5. `src/predict.py` forecasts the next day and appends to `data/predictions/predictions.csv`.
6. `app.py` is the Streamlit dashboard.

Features: PM2.5 lags of 1, 2, 3 and 7 days, a 7-day rolling mean, month, day of week and city. No feature uses information from the target day or later.

## Automation

`.github/workflows/daily.yml` runs at about 07:00 IST (01:30 UTC) and can be started manually from the Actions tab. It fetches new data, rebuilds the daily table, forecasts the next day and commits the changed files. GitHub may delay scheduled runs.

## Data and credits

- Air quality data: [Open-Meteo](https://open-meteo.com) Air Quality API, licensed CC BY 4.0. The free API is for non-commercial use.
- The underlying data comes from the CAMS ENSEMBLE data provider. Contains modified Copernicus Atmosphere Monitoring Service information, 2026.
- For India the values are CAMS model output at about 45 km resolution, not local sensor readings.

## Limitations

- The model was trained on data up to 30 November 2025 and is not retrained automatically.
- Accuracy is measured on a single holdout period, and the number of stored live forecasts is still small.
- The target is modelled data, not station measurements.
- The model uses pollution history only; weather variables are not included.

## Run locally

Commands are for Windows PowerShell with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-train.txt
python src/fetch_data.py
python src/prepare_data.py
python src/features.py
python src/train.py
python src/predict.py
python -m streamlit run app.py
```

`requirements.txt` holds the runtime packages used by the workflow and the dashboard. `requirements-train.txt` adds scikit-learn and MLflow for training.

## Project structure

```text
.github/workflows/daily.yml   scheduled workflow
app.py                        Streamlit dashboard
data/raw/                     hourly downloads
data/processed/               daily table
data/predictions/             stored forecasts
docs/project-log.md           decisions and results
models/pm25_lgbm.txt          trained model
reports/                      baseline and model metrics
src/                          pipeline scripts
requirements.txt              runtime packages
requirements-train.txt        training packages
```
