import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

# Parameters
CSV_PATH = 'btc_usd_history.csv'
MODEL_PATH = 'btc_rf_model.joblib'
FORECAST_DAYS = 7
LAG_DAYS = 14

# Load data
df = pd.read_csv(CSV_PATH, skiprows=[1])

# Feature engineering: create lag features for closing price
for lag in range(1, LAG_DAYS + 1):
    df[f'Close_lag_{lag}'] = df['Close'].shift(lag)

# Drop rows with NaN values (from lagging)
df = df.dropna()

# Prepare features and targets
X = df[[f'Close_lag_{lag}' for lag in range(1, LAG_DAYS + 1)]]
y = df['Close']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f'Test MSE: {mse:.2f}')

# Save model
joblib.dump(model, MODEL_PATH)
print(f'Model saved to {MODEL_PATH}')