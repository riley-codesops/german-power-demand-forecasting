# German Power Demand Forecasting

This project builds a practical baseline for short-horizon German electricity demand forecasting from a daily-updated Kaggle dataset derived from the ENTSO-E Transparency Platform.

## Goal

Forecast quarter-hourly German power demand with a lightweight model that can run in a bare Python environment. The current baseline trains on the most recent year of data and combines short-lag load persistence, renewable forecasts, and calendar seasonality, then compares that model against naive persistence baselines.

## Dataset

- Kaggle ref: `samithsachidanandan/german-power-consumption`
- License: `MIT`
- Update frequency: `daily`
- Coverage claimed by dataset author: `2015 to present`
- Primary target column: `load_Actual Load`

Latest validation run found:

- `387,503` rows
- `98` missing target values
- coverage from `2015-01-01 00:00:00+01:00` through `2026-06-07 23:45:00+02:00`
- two major contiguous segments: `2015-01-01` to `2018-09-30` and `2019-01-01` to `2026-06-07`
- one large gap from `2018-09-30T23:45:00+02:00` to `2019-01-01T00:00:00+01:00`
- recurring `23:30:00` year-boundary irregularities and one `22:30:00` daylight-saving irregularity, so feature engineering now checks timestamp alignment explicitly instead of trusting fixed row offsets

The source CSV stays in the shared workspace download folder:

[`C:\Users\USER\Documents\Energy Kaggle Agent\.downloads\german_power_consumption\power_consumption_germany.csv`](C:/Users/USER/Documents/Energy%20Kaggle%20Agent/.downloads/german_power_consumption/power_consumption_germany.csv)

## Structure

- `app.py`: Streamlit scenario dashboard for interactive load forecasting.
- `scripts/build_app_snapshot.py`: packages recent forecastable scenarios into a repo-safe artifact for hosted app use.
- `scripts/validate_dataset.py`: schema and time-series checks with a JSON summary.
- `scripts/train_baseline.py`: trains a no-dependency ridge regression baseline and writes holdout metrics.
- `src/german_power_demand_forecasting/dataset.py`: reusable CSV loading and summary logic.
- `src/german_power_demand_forecasting/model.py`: shared feature engineering and prediction logic used by both training and the app.
- `artifacts/`: generated validation and modeling outputs.
- `data/README.md`: acquisition notes and source details.

## How To Run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts/validate_dataset.py
.venv\Scripts\python.exe scripts/train_baseline.py
.venv\Scripts\python.exe scripts/build_app_snapshot.py
.venv\Scripts\python.exe -m streamlit run app.py
```

Both scripts default to the Kaggle download path above. You can override the path with `--csv`.

Local app URL after startup:

- [http://127.0.0.1:8501](http://127.0.0.1:8501)

## Interactive GUI

The Streamlit dashboard lets you:

- pick a recent reference timestamp from the dataset
- edit the previous 15-minute, previous-day, and previous-week load inputs
- edit solar, offshore wind, and onshore wind forecasts
- view the updated predicted load instantly
- inspect the trained model weights and holdout metrics used by the app

Hosted deployments use [`artifacts/app_snapshot.json`](C:/Users/USER/Documents/Energy%20Kaggle%20Agent/projects/german-power-demand-forecasting/artifacts/app_snapshot.json) so the app can run without the full Kaggle CSV or Kaggle credentials on the server.

## Current Modeling Approach

The current ridge baseline predicts load using:

- the previous 15-minute load
- the difference between the previous 15-minute load and the same slot 24 hours earlier
- the difference between the previous 15-minute load and the same slot 7 days earlier
- current solar forecast
- current offshore wind forecast
- current onshore wind forecast
- quarter-hour-of-day sine and cosine terms
- weekday sine and cosine terms
- a weekend indicator
- a German public-holiday indicator
- indicators for the day before and day after a German public holiday

The model trains on the most recent 365 days before the holdout window, but it will not move the training window across the 2018 Q4 gap. Lag features are only used when the source timestamps match the expected 15-minute, 24-hour, and 7-day offsets exactly. The evaluation window is the last 28 days of the file. Metrics reported:

- `MAE`
- `RMSE`
- `MAPE`

## Current Results

From the latest run against the holdout window `2026-05-11` through `2026-06-07`:

- Recent-history ridge baseline: `MAE 458.88`, `RMSE 719.41`, `MAPE 0.95%`
- Naive previous-step baseline: `MAE 504.81`, `RMSE 766.20`, `MAPE 1.04%`
- Naive previous-day baseline: `MAE 4240.49`, `RMSE 6105.65`, `MAPE 8.68%`

The revised model now beats the strongest naive benchmark by about `9.1%` on MAE and `6.1%` on RMSE, while being more robust to timestamp anomalies in the source file.

## Next Improvements

- Add a lightweight hyperparameter sweep over ridge strength and training-history length to quantify whether the latest gains are stable.
- Add richer calendar and weather context, then benchmark against tree-based models once the environment allows a fuller ML stack.
- Introduce portfolio-quality targets that are realistic for noisy power-demand data instead of pursuing mathematically negligible error.
- Investigate whether the repeated New Year truncation pattern is a Kaggle extraction issue or a behavior inherited from the underlying ENTSO-E source.
- Train a stronger gradient-boosted or probabilistic model once a scientific Python stack is available.
- Extend the project to probabilistic peak-load risk monitoring for grid operations or trading support.

## GitHub And Deployment Status

- Local Streamlit deployment is working from the project virtual environment.
- GitHub repository is live at [riley-codesops/german-power-demand-forecasting](https://github.com/riley-codesops/german-power-demand-forecasting).
- Streamlit Community Cloud deployment is now structurally ready because the repo includes `app.py`, `requirements.txt`, `.streamlit/config.toml`, and the deployment-safe snapshot artifact.
