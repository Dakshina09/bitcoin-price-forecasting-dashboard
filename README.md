
# Bitcoin Price Forecasting and Backtesting Dashboard

## Project Overview

This project predicts Bitcoin's next-day closing price using historical BTC-USD data from Yahoo Finance.

The project compares:

1. Naive Baseline
2. LSTM deep learning model
3. XGBoost regression model

It also includes feature importance analysis, walk-forward validation, backtesting, and a Streamlit dashboard for latest-day inference.

## Dataset

- Source: Yahoo Finance
- Asset: BTC-USD
- Frequency: Daily
- Start Date: 2018-01-01
- Target: Next-day closing price

## Features Used

The model uses technical indicators and market-based features such as:

- Close price
- Volume
- RSI
- MACD
- Bollinger Bands
- Daily returns
- Moving averages
- Rolling volatility

## Methodology

A time-based train-validation-test split was used.

- Training period: 2018-02-03 to 2023-12-08
- Validation period: 2023-12-09 to 2025-03-09
- Test period: 2025-03-10 to 2026-06-10

Scaling was fitted only on the training data to prevent data leakage.

## Model Results

| Model | RMSE USD | MAE USD |
|---|---:|---:|
| Naive Baseline | 1941.91 | 1413.88 |
| LSTM | 20407.32 | 16755.03 |
| XGBoost | 36275.08 | 32023.63 |

LSTM Direction Accuracy: 52.90%

## Feature Importance

The top XGBoost features were:

- Close: 0.4360\n- MA_7: 0.4293\n- BB_UPPER: 0.1139\n- BB_LOWER: 0.0105\n- MA_21: 0.0032\n

These features show which technical indicators contributed most to the model's predictions.

## Backtesting

A simple trading strategy was tested:

- Buy Bitcoin when the model predicts tomorrow's closing price will be higher than today's closing price.
- Stay out of the market otherwise.
- Transaction cost: 0.1%

Buy and Hold Return: -38.97%  
Model Strategy Return After Cost: -12.18%

## Walk-Forward Validation

Walk-forward validation was used to evaluate model performance across multiple time periods, which is more realistic for financial time-series forecasting.

## Streamlit Dashboard

The dashboard fetches latest Bitcoin data from Yahoo Finance, calculates indicators, loads the trained model, and outputs the predicted next-day closing price.

https://bitcoin-price-forecasting-dashboard.streamlit.app/

## Limitations

Bitcoin is highly volatile and difficult to forecast.  
This project is for educational purposes only and should not be used as financial advice.

A model can have reasonable RMSE but still fail to beat Buy and Hold in real trading performance.
