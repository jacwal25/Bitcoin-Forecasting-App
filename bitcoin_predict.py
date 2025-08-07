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
    # Use the last LAG_DAYS closing prices
    return closes[-LAG_DAYS:]

def predict_next_days():
    model = joblib.load(MODEL_PATH)
    lags = load_recent_lags()
    # Update the most recent lag with the real-time price
    realtime_price = fetch_realtime_btc_price()
    if realtime_price is not None:
        lags[-1] = realtime_price
    preds = []
    for _ in range(FORECAST_DAYS):
        X = np.array(lags[-LAG_DAYS:]).reshape(1, -1)
        pred = model.predict(X)[0]
        preds.append(pred)
        lags.append(pred)  # roll forward
    return preds

if __name__ == "__main__":
    preds = predict_next_days()
    print("Predicted BTC-USD closing prices for the next 7 days:")
    for i, price in enumerate(preds, 1):
        print(f"Day {i}: ${price:.2f}")