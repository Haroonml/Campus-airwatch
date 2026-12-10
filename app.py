from datetime import date, timedelta
from pathlib import Path
import csv
import numpy as np
import streamlit as st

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



st.set_page_config(page_title="Campus AirWatch | Phagwara", layout="centered")
st.markdown("""
<style>
.stApp {background:#f2f6ef;color:#013220;font-family:Inter,Arial,sans-serif}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:960px;padding-top:3.8rem}
.hero {position:relative;isolation:isolate;overflow:hidden;background:#013220;
 color:#fff;border-radius:22px;padding:clamp(24px,5vw,56px);margin-bottom:24px}
.hero:after {content:"";position:absolute;z-index:-1;inset:0;
 background:repeating-radial-gradient(ellipse at 109% 110%,transparent 0 15px,
 #a2db793b 16px 17px,transparent 18px 27px);
 mask-image:linear-gradient(90deg,transparent 8%,black 92%)}
.hero small {font:600 .82rem Inter,Arial,sans-serif;color:#dcf5cb;letter-spacing:.07em}
.hero h1 {font:750 clamp(2.8rem,8vw,5.7rem)/1 Inter,Arial,sans-serif;
 color:white;letter-spacing:-.065em;margin:.35em 0 .15em;padding:0}
.hero h1 span {color:#c4ff73}
.hero p {margin:0;color:white;font-size:1.08rem}
[data-testid="stMetric"] {background:#013220;color:#fff;border-radius:14px;padding:18px 20px}
[data-testid="stMetricLabel"] p {color:#def2df}
[data-testid="stMetricValue"] {color:#c4ff73}
[data-testid="stWidgetLabel"] p,.stApp h3 {color:#013220}
.stApp button:focus-visible {outline:3px solid #459959;outline-offset:3px}
.stButton button {background:#013220;color:white;border:1px solid #013220;border-radius:24px;
 padding:.4rem 1.25rem}
.stButton button:hover {background:#c4ff73;color:#013220;border-color:#013220}
.details {color:#365744;font-size:.9rem}
</style>
""", unsafe_allow_html=True)
st.markdown("""
<section class="hero"><small>PHAGWARA &nbsp; / &nbsp; PUNJAB</small>
<h1>Campus <span>AirWatch</span></h1>
<p>Daily PM2.5 forecasts from the previous three days of air readings.</p></section>
""", unsafe_allow_html=True)

day = st.selectbox("Explore a historical forecast", test_dates, index=len(test_dates)-1,
                   format_func=lambda d: d.strftime("%d %B %Y"))
i = test_dates.index(day)
left, right = st.columns(2)
left.metric("Model forecast · µg/m³", f"{forecast[i]:.1f}")
right.metric("Yesterday’s reading · µg/m³", f"{baseline[i]:.1f}")

if st.session_state.get("selected_day") != day:
    st.session_state.selected_day = day
    st.session_state.revealed = False
if st.button("Reveal measured value", disabled=st.session_state.revealed):
    st.session_state.revealed = True
if st.session_state.revealed:
    error = abs(actual[i] - forecast[i])
    st.write(f"**Measured {actual[i]:.1f} µg/m³** · Model missed by {error:.1f} µg/m³.")

st.subheader("The three days behind this forecast")
history = [day - timedelta(days=n) for n in (3, 2, 1)]
st.bar_chart({"Date": [d.strftime("%d %b") for d in history],
              "PM2.5 (µg/m³)": [readings[d] for d in history]},
             x="Date", y="PM2.5 (µg/m³)", color="#237447")

with st.expander("How well did the model perform?"):
    st.write(f"Across the five test days, the model’s mean absolute error was "
             f"**{mean_error(forecast):.1f} µg/m³**. Repeating yesterday’s reading "
             f"scored **{mean_error(baseline):.1f} µg/m³**. Lower is better.")
    st.write("The baseline won this short test. More station observations across "
             "seasons would give a stronger evaluation.")
st.markdown('<p class="details">Historical station summaries near Phagwara, through '
            '10 December 2026. Daily averages use the hours reported. '
            '<a style="color:#145b39" href="https://cerns.io/in/phagwara/history?range=20d">'
            'Data source</a></p>', unsafe_allow_html=True)
