# Project 6 — Time Series Forecasting with Lag Features (Synthetic Energy Load)

**Goal:** Forecast next-day energy load using classic ML with engineered lag/rolling features.

## Why this project?
Graduate admissions love to see end-to-end pipelines beyond textbook ARIMA/LSTM. This shows:
- Feature engineering for time series (lags/rollings, calendar effects)
- Proper train/validation splits that respect time
- Baseline vs tuned model comparison
- Reproducible scripts and plots

## Project Structure
```
Project6_TimeSeries_Forecasting/
  ├─ data/
  │   └─ energy_load.csv
  ├─ outputs/
  ├─ src/
  │   ├─ generate_data.py
  │   ├─ featurize.py
  │   ├─ train_baseline.py
  │   └─ train_tuned.py
  ├─ tests/
  │   └─ test_shapes.py
  ├─ requirements.txt
  └─ README.md
```

## Quickstart
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/featurize.py
python src/train_baseline.py
python src/train_tuned.py
```

- Models and plots are saved in `outputs/`.
- Data is synthetic: safe and reproducible.

## Methods
- Baseline: LinearRegression on simple lags.
- Tuned: RandomForestRegressor with lag/rolling windows + calendar features.
- Metrics: MAE, RMSE, MAPE.

## Notes to Reviewers
- Demonstrates leakage-avoidant splits.
- Clear code comments + unit test.
