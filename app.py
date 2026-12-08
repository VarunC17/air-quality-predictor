"""Streamlit dashboard for the next-day PM2.5 forecasts."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DAILY_CSV = ROOT / "data" / "processed" / "pm25_daily.csv"
PREDICTIONS_CSV = ROOT / "data" / "predictions" / "predictions.csv"
METRICS_CSV = ROOT / "reports" / "model_metrics.csv"

st.set_page_config(page_title="India PM2.5 Forecast", layout="wide")


@st.cache_data(ttl=3600)
def load_csv(path, date_columns):
    """Read a CSV file; cached for one hour so new commits show up."""
    return pd.read_csv(path, parse_dates=date_columns)


st.title("Next-day PM2.5 forecast for five Indian cities")
st.write(
    "Daily average PM2.5 (µg/m³) for Delhi, Mumbai, Bengaluru, Chennai and Kolkata, "
    "predicted one day ahead with a LightGBM model."
)

for required in (DAILY_CSV, PREDICTIONS_CSV, METRICS_CSV):
    if not required.exists():
        st.warning(f"Missing data file: {required.name}")
        st.stop()

daily = load_csv(DAILY_CSV, ["day"])
predictions = load_csv(PREDICTIONS_CSV, ["forecast_date"])
metrics = load_csv(METRICS_CSV, [])

forecast_date = predictions["forecast_date"].max()
latest_forecast = predictions[predictions["forecast_date"] == forecast_date]
last_observed = daily.sort_values("day").groupby("city").tail(1)

st.subheader(f"Forecast for {forecast_date.strftime('%d %b %Y')}")
columns = st.columns(len(latest_forecast))
for column, (_, row) in zip(columns, latest_forecast.iterrows()):
    observed = last_observed[last_observed["city"] == row["city"]].iloc[0]
    change = row["predicted_pm25"] - observed["pm25"]
    column.metric(
        row["city"],
        f"{row['predicted_pm25']:.1f}",
        delta=f"{change:+.1f} vs last observed day",
        delta_color="inverse",
    )
st.caption(f"Last observed day in the data: {daily['day'].max().strftime('%d %b %Y')}.")

st.subheader("Recent history")
city = st.selectbox("City", sorted(daily["city"].unique()))
history = daily[daily["city"] == city].sort_values("day").tail(90)
chart = history[["day", "pm25"]].rename(columns={"pm25": "Observed"})
chart["Forecast"] = float("nan")

city_forecast = latest_forecast[latest_forecast["city"] == city].iloc[0]
chart.loc[chart.index[-1], "Forecast"] = chart.iloc[-1]["Observed"]
chart = pd.concat(
    [
        chart,
        pd.DataFrame(
            {
                "day": [forecast_date],
                "Observed": [float("nan")],
                "Forecast": [city_forecast["predicted_pm25"]],
            }
        ),
    ],
    ignore_index=True,
)
st.line_chart(chart, x="day", y=["Observed", "Forecast"])
st.caption("The forecast line connects the last observed day to the predicted value.")

st.subheader("Model accuracy")
scores = metrics.rename(
    columns={
        "city": "City",
        "baseline_mae": "Baseline MAE",
        "model_mae": "Model MAE",
        "days": "Test days",
        "improvement_pct": "Improvement (%)",
    }
)
st.dataframe(scores, hide_index=True)
st.caption(
    "MAE is the mean absolute error in µg/m³ (lower is better). The baseline predicts "
    "that tomorrow equals today. Scores come from a held-out test period starting "
    "1 Dec 2025, measured when the model was trained."
)

with st.expander("All stored forecasts"):
    log = predictions.sort_values(["forecast_date", "city"], ascending=[False, True])
    st.dataframe(log, hide_index=True)

st.divider()
st.caption(
    "Data: Open-Meteo Air Quality API, based on Copernicus Atmosphere Monitoring Service "
    "(CAMS) model output at about 45 km resolution. Values are model estimates, not "
    "local sensor readings."
)
