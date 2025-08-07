import streamlit as st
import pandas as pd
import numpy as np
import joblib
from bitcoin_realtime import fetch_realtime_btc_price

MODEL_PATH = 'btc_rf_model.joblib'
LAG_DAYS = 14
FORECAST_DAYS = 7
CSV_PATH = 'btc_usd_history.csv'

def load_recent_lags():
    df = pd.read_csv(CSV_PATH, skiprows=[1])
    closes = df['Close'].tolist()
    return closes[-LAG_DAYS:]

def predict_next_days():
    model = joblib.load(MODEL_PATH)
    lags = load_recent_lags()
    realtime_price = fetch_realtime_btc_price()
    if realtime_price is not None:
        lags[-1] = realtime_price
    preds = []
    for _ in range(FORECAST_DAYS):
        X = np.array(lags[-LAG_DAYS:]).reshape(1, -1)
        pred = model.predict(X)[0]
        preds.append(pred)
        lags.append(pred)
    return preds, realtime_price

st.title('Bitcoin Price Forecast (1-7 Days)')

if st.button('Refresh Prediction'):
    with st.spinner('Predicting...'):
        preds, realtime_price = predict_next_days()
        st.success('Prediction complete!')
        st.write(f"Latest real-time BTC-USD price: ${realtime_price:.2f}")
        df_pred = pd.DataFrame({
            'Day': [f'Day {i+1}' for i in range(FORECAST_DAYS)],
            'Predicted Close Price': preds
        })
        st.table(df_pred)
        st.line_chart(df_pred.set_index('Day'))
else:
    st.info('Click the button to get the latest 7-day Bitcoin price forecast.')