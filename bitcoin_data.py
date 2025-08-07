import yfinance as yf
import pandas as pd

def fetch_bitcoin_data(period='5y', interval='1d', save_csv=True, csv_path='btc_usd_history.csv'):
    # Download historical BTC-USD data
    btc = yf.download('BTC-USD', period=period, interval=interval)
    btc = btc.dropna()
    btc.reset_index(inplace=True)
    if save_csv:
        btc.to_csv(csv_path, index=False)
    return btc

if __name__ == "__main__":
    df = fetch_bitcoin_data()
    print(df.head())