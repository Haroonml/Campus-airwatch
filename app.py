from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
DAY = timedelta(days=1)
MIN_TRAIN = 30
MIN_COMPARISON = 10
METHODS = {"persistence": "Yesterday", "recent_mean": "3-day mean", "ridge": "Ridge"}
LEVELS = [
    (30, "Good", "#d2f2b4", "Minimal impact is expected at this level."),
    (60, "Satisfactory", "#e4ed97", "Sensitive people may experience minor breathing discomfort."),
    (90, "Moderate", "#ffe38a", "People with lung or heart conditions may experience breathing discomfort."),
    (120, "Poor", "#ffc185", "Prolonged exposure may cause breathing discomfort."),
    (250, "Very Poor", "#ffa59a", "Prolonged exposure may increase the risk of respiratory illness."),
    (math.inf, "Severe", "#efb4d9", "This level can affect healthy people and worsen existing health conditions."),
]


class Row(NamedTuple):
    day: date
    measured: float
    yesterday: float
    recent_mean: float


def aqi_category(pm25: float) -> str:
    """Classify a concentration against the upper bounds of the PM2.5 bands."""
    if not math.isfinite(pm25) or pm25 < 0:
        raise ValueError("PM2.5 must be finite and nonnegative.")
    return next(name for upper, name, _, _ in LEVELS if pm25 <= upper)


@st.cache_data(show_spinner=False)
def load_data(raw: bytes) -> tuple[dict, dict]:
    """Parse one daily record per line and keep the best-covered valid duplicate."""
    lines = raw.decode("utf-8-sig").splitlines()
    header_at = next((i for i, line in enumerate(lines) if line.strip()), None)
    if header_at is None:
        raise ValueError("The CSV is empty. Add a header and daily readings.")
    header = [name.strip().lower() for name in next(csv.reader([lines[header_at]]))]
    required = {"date", "pm25", "hours"}
    if not required.issubset(header) or len(set(header)) != len(header):
        raise ValueError("The CSV needs unique columns named date, pm25 and hours.")
    records = {}
    stats = dict(blank=header_at, malformed=0, duplicate=0, short=0, missing=0)
    for line in lines[header_at + 1:]:
        if not line.strip():
            stats["blank"] += 1
            continue
        try:
            fields = next(csv.reader([line], strict=True))
            row = dict(zip(header, fields, strict=True))
            day = date.fromisoformat(row["date"].strip())
            value = float(row["pm25"])
            hours = float(row["hours"])
            if not (math.isfinite(value) and value >= 0 and hours.is_integer() and 0 <= hours <= 24):
                raise ValueError
        except (ValueError, csv.Error):
            stats["malformed"] += 1
            continue
        if day in records:
            stats["duplicate"] += 1
            if records[day][1] > hours:
                continue
        records[day] = (value, int(hours))
    if records:
        stats["first"], stats["last"] = min(records), max(records)
        stats["missing"] = (max(records) - min(records)).days + 1 - len(records)
    stats["short"] = sum(hours < 8 for _, hours in records.values())
    return {d: records[d] for d in sorted(records) if records[d][1] >= 8}, stats


def history_for(data: dict, day: date) -> list:
    """Return three accepted consecutive dates immediately before the target."""
    if day.toordinal() <= 3:
        return []
    days = [day - n * DAY for n in (3, 2, 1)]
    return days if all(d in data for d in days) else []


def build_features(data: dict) -> list[Row]:
    """Use only readings already available before each target date."""
    rows = []
    for day in sorted(data):
        history = history_for(data, day)
        if history:
            values = [data[d][0] for d in history]
            rows.append(Row(day, data[day][0], values[-1], float(np.mean(values))))
    return rows


@st.cache_data(show_spinner=False, max_entries=256)
def fit_model(training: tuple[Row, ...]) -> tuple:
    """Fit ridge on standardized past features with an unpenalized intercept."""
    if len(training) < MIN_TRAIN:
        raise ValueError(f"Ridge needs {MIN_TRAIN} complete training examples.")
    x = np.array([[r.yesterday, r.recent_mean] for r in training])
    y = np.array([r.measured for r in training])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    weights = np.linalg.solve(z.T @ z + np.eye(2), z.T @ (y - y.mean()))
    return center, scale, weights, y.mean(), y.min(), y.max()


def ridge_prediction(training: list[Row], yesterday: float, recent: float) -> float:
    """Clip to the range of earlier training targets only."""
    center, scale, weights, intercept, low, high = fit_model(tuple(training))
    estimate = intercept + (([yesterday, recent] - center) / scale) @ weights
    return float(np.clip(estimate, low, high))


def scores(rows: list[dict], method: str) -> tuple[float, float]:
    """Compute MAE and RMSE on the supplied common dates."""
    errors = np.array([r[method] - r["measured"] for r in rows])
    return float(np.mean(abs(errors))), float(np.sqrt(np.mean(errors ** 2)))


def winner(rows: list[dict], methods: tuple) -> str:
    """Rank by MAE; prefer the earlier, simpler method for numerical ties."""
    best = methods[0]
    for method in methods[1:]:
        if scores(rows, method)[0] < scores(rows, best)[0] - 1e-9:
            best = method
    return best


def choose_method(evaluated: list[dict]) -> str:
    """Promote ridge only after ten common dates and wins over both baselines."""
    common = [r for r in evaluated if r["ridge"] is not None]
    if len(common) >= MIN_COMPARISON:
        return winner(common, tuple(METHODS))
    if evaluated:
        return winner(evaluated, ("persistence", "recent_mean"))
    return "persistence"


def walk_forward_eval(rows: list[Row]) -> list[dict]:
    """Predict each day before adding its outcome to training or selection."""
    evaluated = []
    for i, row in enumerate(rows):
        method = choose_method(evaluated)
        record = dict(date=row.day, measured=row.measured, persistence=row.yesterday,
                      recent_mean=row.recent_mean, ridge=None, training_days=i)
        if i >= MIN_TRAIN:
            record["ridge"] = ridge_prediction(rows[:i], row.yesterday, row.recent_mean)
        record["forecast_method"] = method
        record["forecast"] = record[method]
        for key in (*METHODS, "forecast"):
            value = record[key]
            record[key + "_abs_error"] = None if value is None else abs(value - row.measured)
        evaluated.append(record)
    return evaluated

def plot_day(data: dict, row: dict, revealed: bool) -> None:
    """Offset same-day point symbols horizontally so equal values remain visible."""
    import altair as alt
    import pandas as pd

    target = row["date"]
    points = [{"Day": d.isoformat(), "Value": data[d][0], "Series": "History"}
              for d in history_for(data, target)]
    series = {"Forecast": row["forecast"], "Yesterday": row["persistence"],
              "3-day mean": row["recent_mean"]}
    if row["ridge"] is not None and row["forecast_method"] != "ridge":
        series["Ridge candidate"] = row["ridge"]
    if revealed:
        series["Measured"] = row["measured"]
    points.extend({"Day": target.isoformat(), "Value": v, "Series": k}
                  for k, v in series.items())
    base = alt.Chart(pd.DataFrame(points)).encode(
        x=alt.X("Day:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Value:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True)),
    )
    lines = base.transform_filter(alt.datum.Series == "History").mark_line(color="#276948")
    dots = base.mark_point(filled=True, size=105).encode(
        color=alt.Color("Series:N", scale=alt.Scale(scheme="dark2"),
                        legend=alt.Legend(orient="bottom", columns=3)),
        shape="Series:N",
        xOffset=alt.XOffset("Series:N", scale=alt.Scale(range=[-16, 16])),
        tooltip=["Day:N", "Series:N", alt.Tooltip("Value:Q", format=".1f")],
    )
    refs = pd.DataFrame({"Level": [15, 60], "Reference": ["WHO 24-hour · 15", "CPCB 24-hour · 60"]})
    guide = alt.Chart(refs).encode(y="Level:Q")
    chart = (guide.mark_rule(strokeDash=[5, 4], color="#777") + lines + dots
             + guide.mark_text(align="left", dy=-8, color="#555").encode(
                 x=alt.value(4), text="Reference:N"))
    st.altair_chart(chart.properties(height=300), use_container_width=True)


def main() -> None:
    """Render the explorer using a snapshot of the bundled CSV."""
    import pandas as pd

    title = "PM2.5 forecast vs baseline explorer"
    st.set_page_config(page_title=title, layout="centered")
    if (ROOT / "styles.css").exists():
        st.html(ROOT / "styles.css")
    st.markdown(f'<section class="hero"><small>PHAGWARA / PUNJAB</small>'
                f'<h1 style="font-size:clamp(2rem,5vw,3.5rem)">{title}</h1></section>',
                unsafe_allow_html=True)
    st.caption("Source: phagwara_daily.csv — station daily summaries (days with fewer than 8 hours excluded)")
    with st.expander("About / limitations"):
        st.write("This is a student demo, not an official AQI source. The category refers only to "
                 "PM2.5. CPCB uses at least 16 hours for a pollutant sub-index; the demo accepts "
                 "8 hours. Partial-day readings cannot establish compliance with a 24-hour limit.")
        st.write("A tiny dataset can change winners with one unusual day. The model omits wind, "
                 "humidity, temperature and boundary layer height. Seasonal events such as stubble "
                 "burning can change pollution patterns.")
        st.write("CPCB 24-hour standard: 60 µg/m³. WHO 24-hour guideline: 15 µg/m³, assessed "
                 "using the annual 99th percentile of daily means.")
        st.markdown("[CPCB AQI methodology](https://www.cpcb.nic.in/National-Air-Quality-Index/) · "
                    "[WHO air quality guidelines](https://www.who.int/publications/i/item/9789240034228)")
        st.caption("TODO: verify the station name and original data provider. Snapshot obtained from "
                   "CERNS.IO daily summaries near Phagwara.")
    try:
        data, stats = load_data((ROOT / "phagwara_daily.csv").read_bytes())
    except (OSError, ValueError, csv.Error) as exc:
        st.error(f"Could not load phagwara_daily.csv. {exc}")
        return
    rows = build_features(data)
    if "first" in stats:
        st.caption(f"File coverage: {stats['first']} to {stats['last']}.")
    with st.expander("Data quality and exclusions", expanded=not bool(rows)):
        st.write(f"{len(data)} accepted days · {stats['short']} days below 8 hours · "
                 f"{stats['missing']} missing calendar dates within file coverage.")
        st.write(f"{stats['malformed']} malformed rows · {stats['blank']} blank rows · "
                 f"{stats['duplicate']} duplicate rows. The entry with most hours wins; "
                 "the last valid entry wins a tie.")
        st.write(f"{len(data) - len(rows)} accepted days lack three consecutive prior readings "
                 f"(start of record or gap). {len(rows)} complete target days remain.")
    if not data:
        st.warning("No usable readings. Add valid dates, nonnegative PM2.5 values and 8–24 reporting hours.")
        return
    latest = max(data)
    value, hours = data[latest]
    category = aqi_category(value)
    _, _, color, advisory = next(level for level in LEVELS if level[1] == category)
    st.subheader("Latest reading")
    st.metric(f"{latest:%d %B %Y} · {hours} reporting hours", f"{value:.1f} µg/m³")
    st.markdown(f'<span style="background:{color};color:#162018;padding:4px 12px;border-radius:16px">'
                f'{category}</span> &nbsp; PM2.5 concentration band', unsafe_allow_html=True)
    st.write(advisory)
    if hours < 16:
        st.caption("Indicative band only: fewer than 16 reporting hours.")
    evaluated = walk_forward_eval(rows)
    common = [r for r in evaluated if r["ridge"] is not None]
    if len(rows) < MIN_TRAIN:
        st.warning(f"Ridge needs {MIN_TRAIN} complete training targets; only {len(rows)} are "
                   "available. Its accuracy cannot yet be compared with persistence.")
    if stats["last"] < date.max:
        tomorrow = stats["last"] + DAY
        history = history_for(data, tomorrow)
        if history:
            method = choose_method(evaluated)
            recent = float(np.mean([data[d][0] for d in history]))
            next_value = data[latest][0] if method == "persistence" else recent
            if method == "ridge":
                next_value = ridge_prediction(rows, data[latest][0], recent)
            st.subheader("Next-day forecast")
            st.metric(f"{tomorrow:%d %B %Y} · {METHODS[method]}", f"{next_value:.1f} µg/m³")
            confidence = (f"Low confidence: trained on {len(rows)} days." if method == "ridge"
                          else f"Low confidence: baseline uses no fitted parameters. "
                               f"{len(rows)} complete days available for comparison.")
            st.caption(confidence)
            st.write("Input readings (µg/m³): " + " · ".join(
                f"{d:%d %b}: {data[d][0]:.1f}" for d in history))
        else:
            st.info("A next-day forecast needs three consecutive accepted days at the end of the file.")
    if not evaluated:
        st.info("Historical comparisons need four consecutive accepted calendar days.")
        return
    st.subheader("Walk-forward results")
    comparable = common or evaluated
    methods = tuple(METHODS) if common else ("persistence", "recent_mean")
    best = winner(comparable, methods)
    ties = [METHODS[m] for m in methods if abs(scores(comparable,m)[0]-scores(comparable,best)[0]) < 1e-9]
    st.write("**Lowest MAE on shared dates:** " + " / ".join(ties))
    def score_table(records: list, keys: tuple) -> list:
        result = []
        for key in keys:
            mae, rmse = scores(records, key)
            result.append({"Method": METHODS[key], "MAE (µg/m³)": round(mae,2),
                           "RMSE (µg/m³)": round(rmse,2), "Test days": len(records)})
        return result
    st.dataframe(pd.DataFrame(score_table(comparable, methods)), hide_index=True)
    if best == "persistence" and len(ties) == 1:
        st.write("None of the evaluated alternatives beat persistence on these dates.")
    if common:
        if scores(common,"ridge")[0] >= scores(common,"persistence")[0] - 1e-9:
            st.write("Ridge did not beat persistence on the shared dates.")
        with st.expander("Baselines across every eligible date"):
            st.dataframe(pd.DataFrame(score_table(evaluated, ("persistence","recent_mean"))),
                         hide_index=True)
    if len(comparable) < 30:
        st.warning("This short evaluation is unreliable for judging performance across seasons.")
    st.caption("Each fold uses only earlier dates. Ridge uses yesterday and the 3-day mean, "
               "standardized on the training fold, with penalty 1. Predictions are clipped to "
               "the training target range. Ridge is used for forecasts only after 10 prior "
               "shared test days and lower MAE than both baselines. Ties favor simpler methods.")
    st.subheader("Explore a test date")
    def clear_reveal() -> None:
        st.session_state["revealed"] = False
    index = st.selectbox("Forecast date", range(len(evaluated)), index=len(evaluated)-1,
                         format_func=lambda i: str(evaluated[i]["date"]), on_change=clear_reveal)
    row = evaluated[index]
    st.metric(f"Forecast · {METHODS[row['forecast_method']]}", f"{row['forecast']:.1f} µg/m³")
    if st.button("Reveal measured value"):
        st.session_state["revealed"] = True
    revealed = st.session_state.get("revealed", False)
    if revealed:
        st.write(f"Measured **{row['measured']:.1f} µg/m³** · Forecast absolute error "
                 f"**{row['forecast_abs_error']:.1f} µg/m³**")
    plot_day(data, row, revealed)
    st.download_button("Download evaluation CSV", pd.DataFrame(evaluated).to_csv(index=False),
                       file_name="phagwara_walk_forward.csv", mime="text/csv")


if __name__ == "__main__":
    main()
