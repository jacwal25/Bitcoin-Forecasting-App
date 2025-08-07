import yfinance as yf
from datetime import datetime

def fetch_realtime_btc_price():
    btc = yf.Ticker('BTC-USD')
    data = btc.history(period='1d', interval='1m')
    if not data.empty:
        latest = data.iloc[-1]
        print(f"{datetime.now()}: Latest BTC-USD price: ${latest['Close']:.2f}")
        return latest['Close']
    else:
        print("No real-time data available.")
        return None

if __name__ == "__main__":
    fetch_realtime_btc_price()