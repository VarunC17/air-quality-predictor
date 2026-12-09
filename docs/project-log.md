# Project log

A record of the main decisions and results.

## Scope

Predict the next day's average PM2.5 for Delhi, Mumbai, Bengaluru, Chennai and Kolkata, refresh the forecast automatically and publish it in a dashboard.

## Data source

- **Decision:** use the Open-Meteo Air Quality API (hourly `pm2_5`, timezone `Asia/Kolkata`). It is free and needs no key.
- **Consequence:** for India the values are CAMS model output at about 45 km resolution, not local sensor readings. This is stated in the README and the dashboard.
- History starts in August 2022, so downloads begin on 2022-08-01.
- The API also returns forecast hours. Only complete past days are kept: the end date is yesterday in IST.

## Storage and processing

- **Decision:** keep data as CSV files in the repository and query them with DuckDB. The repository stays self-contained and no database server is needed.
- Daily values are the mean of the hourly values. A day is kept only if it has at least 18 valid hours.
- The feature loader raises an error if any day is missing for a city, so gaps cannot pass silently.
- The fetch step retries up to three times with a growing pause and fails visibly if the API stays unavailable.

## Features and leakage control

- Features: PM2.5 lags of 1, 2, 3 and 7 days, a 7-day rolling mean, month, day of week and city.
- The rolling mean is computed on shifted values, so it never includes the target day.
- The count of valid hours is excluded because it describes the target day itself.

## Validation

- **Decision:** split train and test by date, with the test period starting on 2025-12-01. A random split was rejected because neighbouring days are highly similar and would leak information.

## Baseline

- The baseline predicts that tomorrow equals today. Metric: mean absolute error (MAE) in µg/m³.
- Overall baseline MAE on the test period: 9.41.

## Model

- LightGBM regressor with an L1 objective (it matches the MAE metric), 300 trees, learning rate 0.05, 15 leaves, fixed seed 42, city as a categorical feature.
- Runs are tracked with MLflow (local SQLite store). The trained model file is committed so the daily job can predict without retraining.
- **Result:** overall MAE 9.01 against 9.41 for the baseline, about 4.3% lower. The gain differs by city and is smallest for Kolkata (about 1.0%). Per-city scores are in `reports/model_metrics.csv`.
- **Reading:** the model beats the baseline, but only modestly. One plausible reason is that daily PM2.5 changes slowly, so yesterday's value is already a strong predictor. This was not tested.

## Automation

- A GitHub Actions workflow runs at 01:30 UTC (07:00 IST) and can also be started manually.
- It installs only the runtime requirements, fetches data, rebuilds the daily table, forecasts the next day and commits changed files.
- The forecast step refuses to run if the latest data is not yesterday's, and the stored forecast history is merged without duplicates, so reruns are safe.
- GitHub can delay scheduled runs, and it disables schedules in public repositories after a long period without repository activity.

## Dashboard

- Streamlit app deployed on Streamlit Community Cloud from the `main` branch.
- It shows the latest forecasts, a 90-day history per city, the accuracy table and all stored forecasts, with the data credits.
- CSV reads are cached for one hour, so new daily commits appear without a restart.

## Limitations and next steps

- The model was trained on data up to 30 November 2025 and is not retrained automatically.
- Accuracy comes from a single holdout period. The number of stored live forecasts is still small.
- The target is modelled data, not measurements from monitoring stations.
- Features use pollution history only; weather variables are not included.
- Next steps: scheduled retraining, weather features, comparison against station measurements, and a running forecast-versus-actual check.
