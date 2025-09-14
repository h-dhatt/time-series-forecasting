# Time Series Forecasting

This project develops models to forecast financial and economic time series, comparing statistical and machine learning approaches. It demonstrates both interpretability and predictive accuracy.

## Methods
- Traditional models:
  - ARIMA, SARIMA
  - Vector Autoregression (VAR)
- Machine learning models:
  - Random Forests
  - Gradient Boosting
  - Neural networks (LSTM)
- Evaluated with rolling-window cross-validation

## Results
- ARIMA performed best on short, stable series.
- LSTM models captured complex nonlinear patterns but required careful tuning.
- Rolling forecasts and error metrics (RMSE, MAPE) compared across methods.

## Repository Structure
- `data/`: Sample datasets
- `notebooks/`: Forecasting experiments
- `src/`: Model implementations
- `results/`: Forecast plots, error tables
- `README.md`: Project documentation

## Keywords
Time Series, Forecasting, ARIMA, LSTM, Machine Learning, Econometrics
