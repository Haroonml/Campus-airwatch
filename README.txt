Campus AirWatch: PM2.5 forecast vs baseline explorer

Deployment
Upload the extracted files to the connected GitHub repository, keeping tests/test_model.py inside tests. Keep app.py, phagwara_daily.csv, styles.css and requirements.txt together at the repository root. The Streamlit entry point is app.py. The reveal now uses Streamlit session state; the previous app.js is unused.

Run locally (Python 3.11 or newer)
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py

Changes and rationale
1. Yesterday and the trailing 3-day mean are scored from the first eligible target. Ridge requires 30 earlier complete training examples. All model comparisons use the same target dates, and each score includes MAE, RMSE and sample size.
2. The ridge candidate uses two past-only features. Scaling, fitting and prediction clipping use the earlier training fold only. After 10 shared evaluation days it can be selected if it beats both baselines on MAE. Ties favor the simpler method. These are minimum demo thresholds, not statistical guarantees.
3. Historical method selection uses only results known by each forecast date. The overall scoreboard summarizes the complete evaluation. The downloadable CSV includes the selected forecast, its method, the ridge candidate when available, both baselines and absolute errors.
4. The loader checks columns, values, coverage, duplicates and gaps. Loading and fitting are cached. A short dataset still supports readings and baseline results, with explicit warnings about missing model evidence.
5. The latest reading includes coverage and an indicative PM2.5 category. The chart marks the three prior dates, selected forecast, baselines and optional measured value. The reveal resets on date changes. Reference levels are for 24-hour concentrations.
6. The report date range follows the CSV. The about panel identifies the limits of partial-day readings and the unverified original station/provider. The website works offline after its Python dependencies are installed.

Verified snapshot
20 accepted days, 1 day below eight hours and 17 eligible baseline test dates. Yesterday MAE 10.35 and RMSE 12.48; 3-day mean MAE 7.42 and RMSE 9.41 (all in micrograms per cubic metre). No ridge folds yet. The 11 December 2026 estimate of 16.1 is a baseline forecast, not an observation. Earlier printouts use the previous five-day evaluation; update those results before submitting the new version.

Next experiment
Collect six to twelve months of consistently covered daily readings from a verified station. Keep the newest month untouched for a final test. Try wind, humidity, temperature and boundary layer height using historical observations available at prediction time or archived next-day weather forecasts. Never use next-day observed weather as an input to a forecast made the evening before. Compare each method on identical dates, including seasonal changes and pollution spikes. Keep a model only if the improvement holds up on the untouched period.
