
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import ta
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

st.set_page_config(
    page_title='Bitcoin Forecasting Dashboard',
    layout='wide'
)

SEQ_LENGTH = 60

features = [
    'Close',
    'Volume',
    'RSI',
    'MACD',
    'MACD_SIGNAL',
    'MACD_DIFF',
    'BB_UPPER',
    'BB_LOWER',
    'BB_WIDTH',
    'RETURN_1D',
    'RETURN_7D',
    'MA_7',
    'MA_21',
    'VOLATILITY_7D'
]

class BitcoinLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        output = output[:, -1, :]
        output = self.fc(output)
        return output

def prepare_data():
    btc = yf.download(
        'BTC-USD',
        start='2018-01-01',
        auto_adjust=True,
        progress=False
    )

    if isinstance(btc.columns, pd.MultiIndex):
        btc.columns = btc.columns.get_level_values(0)

    btc = btc[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    btc.dropna(inplace=True)

    btc['RSI'] = ta.momentum.RSIIndicator(btc['Close'], window=14).rsi()

    macd = ta.trend.MACD(btc['Close'])
    btc['MACD'] = macd.macd()
    btc['MACD_SIGNAL'] = macd.macd_signal()
    btc['MACD_DIFF'] = macd.macd_diff()

    bb = ta.volatility.BollingerBands(btc['Close'], window=20)
    btc['BB_UPPER'] = bb.bollinger_hband()
    btc['BB_LOWER'] = bb.bollinger_lband()
    btc['BB_WIDTH'] = btc['BB_UPPER'] - btc['BB_LOWER']

    btc['RETURN_1D'] = btc['Close'].pct_change()
    btc['RETURN_7D'] = btc['Close'].pct_change(7)

    btc['MA_7'] = btc['Close'].rolling(7).mean()
    btc['MA_21'] = btc['Close'].rolling(21).mean()

    btc['VOLATILITY_7D'] = btc['RETURN_1D'].rolling(7).std()

    btc.dropna(inplace=True)

    return btc

st.title('Bitcoin Price Forecasting Dashboard')

btc = prepare_data()

feature_scaler = joblib.load('feature_scaler.pkl')
target_scaler = joblib.load('target_scaler.pkl')

model = BitcoinLSTM(input_size=len(features))
model.load_state_dict(
    torch.load('best_bitcoin_lstm.pth', map_location='cpu')
)
model.eval()

latest_features = btc[features].iloc[-SEQ_LENGTH:]

latest_scaled = feature_scaler.transform(latest_features)

latest_tensor = torch.FloatTensor(
    latest_scaled
).unsqueeze(0)

with torch.no_grad():
    prediction_scaled = model(latest_tensor).numpy()

predicted_price = target_scaler.inverse_transform(
    prediction_scaled
)[0][0]

latest_close = btc['Close'].iloc[-1]
latest_date = btc.index[-1].date()

col1, col2, col3 = st.columns(3)

col1.metric('Latest Date', str(latest_date))
col2.metric('Latest BTC Close', f'${latest_close:,.2f}')
col3.metric('Predicted Next Close', f'${predicted_price:,.2f}')

if predicted_price > latest_close:
    st.success('Model Signal: Price expected to increase')
else:
    st.warning('Model Signal: Price expected to decrease or stay weak')

st.subheader('Recent Bitcoin Closing Price')
st.line_chart(btc['Close'].tail(180))

st.subheader('Model Comparison')

try:
    results = pd.read_csv('model_results.csv')
    st.dataframe(results)
except Exception:
    st.info('model_results.csv not found.')

st.subheader('Backtesting Result')

try:
    backtest = pd.read_csv('backtest_results.csv')
    st.line_chart(
        backtest[
            [
                'Buy_Hold_Equity',
                'Strategy_Equity'
            ]
        ]
    )
except Exception:
    st.info('backtest_results.csv not found.')

st.subheader('Feature Importance')

try:
    feature_importance = pd.read_csv('feature_importance.csv')
    st.dataframe(feature_importance)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        feature_importance['Feature'][::-1],
        feature_importance['Importance'][::-1]
    )

    ax.set_title('XGBoost Feature Importance')
    ax.set_xlabel('Importance')

    st.pyplot(fig)

except Exception:
    st.info('feature_importance.csv not found.')

st.subheader('Walk-Forward Validation')

try:
    walk_forward_results = pd.read_csv('walk_forward_results.csv')
    st.dataframe(walk_forward_results)
except Exception:
    st.info('walk_forward_results.csv not found.')

st.caption(
    'This project is for educational purposes only and is not financial advice.'
)
