from datetime import date, timedelta
from pathlib import Path
import csv
import numpy as np

with Path(__file__).with_name("phagwara_daily.csv").open() as source:
    readings = {
        date.fromisoformat(row["date"]): float(row["pm25"])
        for row in csv.DictReader(source) if int(row["hours"]) >= 8
    }

dates, features, targets = [], [], []
for day in sorted(readings):
    history_values = [readings.get(day - timedelta(days=n)) for n in range(1, 4)]
    if None in history_values:
        continue
    dates.append(day)
    features.append([1, np.mean(history_values)])
    targets.append(readings[day])

X, y = np.array(features), np.array(targets)
split = len(y) - 5
if split < 5:
    raise ValueError("At least 10 complete examples are needed.")
weights = np.linalg.lstsq(X[:split], y[:split], rcond=None)[0]
forecast = np.maximum(0, X[split:] @ weights)
actual = y[split:]
baseline = np.array([readings[d - timedelta(days=1)] for d in dates[split:]])
test_dates = dates[split:]
def mean_error(values):
    return np.mean(np.abs(values - actual))


import streamlit as st

st.set_page_config(page_title="Campus AirWatch")
st.title("Campus AirWatch")
st.write("Phagwara, Punjab · Daily PM2.5 forecast")
st.caption("Historical demo using station summaries through 10 December 2026.")
day = st.selectbox("Choose a test date", test_dates, index=len(test_dates) - 1)
i = test_dates.index(day)
history = [day - timedelta(days=n) for n in (3, 2, 1)]
st.line_chart({"Date": history, "PM2.5 (µg/m³)": [readings[d] for d in history]},
              x="Date", y="PM2.5 (µg/m³)")
left, right = st.columns(2)
left.metric("Model forecast", f"{forecast[i]:.1f} µg/m³")
right.metric("Yesterday's reading", f"{baseline[i]:.1f} µg/m³")
if st.button("Reveal measured value"):
    st.metric("Measured daily average", f"{actual[i]:.1f} µg/m³")
    st.write(f"Model error for this date: {abs(forecast[i] - actual[i]):.1f} µg/m³")
with st.expander("Compare all five test days"):
    st.write(f"Average absolute error: model {mean_error(forecast):.1f} µg/m³, "
             f"yesterday baseline {mean_error(baseline):.1f} µg/m³.")
