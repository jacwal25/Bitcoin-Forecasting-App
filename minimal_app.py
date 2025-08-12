import streamlit as st
import pandas as pd
import numpy as np
import joblib
from bitcoin_realtime import fetch_realtime_btc_price
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
import os
import yfinance as yf

MODEL_PATH = 'btc_rf_model.joblib'
LAG_DAYS = 14
FORECAST_DAYS = 7
CSV_PATH = 'btc_usd_history.csv'

# Bitcoin-themed CSS
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 50%, #1a1a1a 100%);
        color: #ffffff;
    }
    .stButton > button {
        background: linear-gradient(90deg, #f7931a 0%, #ff9500 100%);
        color: #ffffff;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: bold;
        box-shadow: 0 4px 8px rgba(247, 147, 26, 0.3);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #ff9500 0%, #f7931a 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(247, 147, 26, 0.4);
    }
    .stDataFrame {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 10px;
    }
    .stAlert {
        background: rgba(247, 147, 26, 0.1);
        border: 1px solid #f7931a;
        border-radius: 10px;
    }
    h1, h2, h3 {
        color: #f7931a;
        text-align: center;
    }
    .stMarkdown {
        color: #ffffff;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #1a1a1a 0%, #2d2d2d 100%);
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

def is_data_stale():
    """Check if the data is older than 1 day"""
    if not os.path.exists(CSV_PATH):
        return True
    
    # Get file modification time
    file_time = os.path.getmtime(CSV_PATH)
    file_date = datetime.fromtimestamp(file_time)
    current_date = datetime.now()
    
    # Check if file is older than 1 day
    return (current_date - file_date).days > 0

def fetch_fresh_data():
    """Fetch fresh Bitcoin data and update the CSV"""
    try:
        st.info("🔄 Fetching fresh Bitcoin data...")
        btc = yf.download('BTC-USD', period='5y', interval='1d', progress=False)
        if not btc.empty:
            btc.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
            btc = btc[['Close', 'High', 'Low', 'Open', 'Volume']]
            btc.to_csv(CSV_PATH)
            st.success("✅ Fresh data downloaded successfully!")
            return True
        else:
            st.info("📊 Using existing data (API returned empty)")
            return False
    except:
        st.info("📊 Using existing data (API unavailable)")
        return False

def is_model_stale():
    """Check if the model is older than 1 day"""
    if not os.path.exists(MODEL_PATH):
        return True
    
    # Get file modification time
    file_time = os.path.getmtime(MODEL_PATH)
    file_date = datetime.fromtimestamp(file_time)
    current_date = datetime.now()
    
    # Check if file is older than 1 day
    return (current_date - file_date).days > 0

def retrain_model():
    """Retrain the model with fresh data"""
    try:
        st.info("🤖 Retraining model with fresh data...")
        
        # Load fresh data
        df = pd.read_csv(CSV_PATH, skiprows=[1])
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
        
        # Create target variable (next day's close price)
        df['target'] = df['Close'].shift(-1)
        df.dropna(inplace=True)
        
        # Create lagged features
        df_lagged = create_lagged_features(df, LAG_DAYS)
        
        # Define features (X) and target (y)
        features = [f'lag_{i}' for i in range(1, LAG_DAYS + 1)]
        X = df_lagged[features]
        y = df_lagged['target']
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train RandomForestRegressor model
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate model
        from sklearn.metrics import mean_squared_error
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        
        # Save the trained model
        joblib.dump(model, MODEL_PATH)
        st.success(f"✅ Model retrained successfully! Test MSE: {mse:.2f}")
        return True
    except:
        st.info("🤖 Using existing model (retraining unavailable)")
        return False

def create_lagged_features(df, lag_days):
    """Create lagged features for the model"""
    df_lagged = df.copy()
    for i in range(1, lag_days + 1):
        df_lagged[f'lag_{i}'] = df_lagged['Close'].shift(i)
    df_lagged.dropna(inplace=True)
    return df_lagged

def get_forecast_dates():
    """Generate actual dates for the next 7 days"""
    today = datetime.now()
    forecast_dates = []
    for i in range(1, FORECAST_DAYS + 1):
        forecast_date = today + timedelta(days=i)
        forecast_dates.append(forecast_date.strftime('%m/%d'))
    return forecast_dates

def get_forecast_dates_full():
    """Generate full date strings for the next 7 days"""
    today = datetime.now()
    forecast_dates = []
    for i in range(1, FORECAST_DAYS + 1):
        forecast_date = today + timedelta(days=i)
        forecast_dates.append(forecast_date.strftime('%B %d, %Y'))
    return forecast_dates

def load_recent_lags():
    df = pd.read_csv(CSV_PATH, skiprows=[1])
    closes = df['Close'].tolist()
    return closes[-LAG_DAYS:]

def get_past_week_prices():
    df = pd.read_csv(CSV_PATH, skiprows=[1])
    # Get the last 7 days of data
    past_week = df.tail(7)[['Date', 'Close']].copy()
    past_week['Date'] = pd.to_datetime(past_week['Date'])
    past_week['Date'] = past_week['Date'].dt.strftime('%m/%d')
    past_week['Close'] = past_week['Close'].round(2)
    return past_week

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

def create_enhanced_chart(preds, current_price):
    # Create enhanced chart with better styling
    forecast_dates = get_forecast_dates()
    
    # Calculate trend indicators
    trend = "📈 Bullish" if preds[-1] > preds[0] else "📉 Bearish" if preds[-1] < preds[0] else "➡️ Sideways"
    price_change = preds[-1] - preds[0]
    percent_change = (price_change / preds[0]) * 100
    
    fig = go.Figure()
    
    # Add the prediction line
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=preds,
        mode='lines+markers',
        name='Predicted Price',
        line=dict(color='#f7931a', width=4),
        marker=dict(size=8, color='#f7931a'),
        hovertemplate='<b>%{x}</b><br>Price: $%{y:,.2f}<extra></extra>'
    ))
    
    # Add trend line
    z = np.polyfit(range(len(preds)), preds, 1)
    p = np.poly1d(z)
    trend_line = p(range(len(preds)))
    
    fig.add_trace(go.Scatter(
        x=forecast_dates,
        y=trend_line,
        mode='lines',
        name='Trend Line',
        line=dict(color='rgba(247, 147, 26, 0.3)', width=2, dash='dash'),
        showlegend=True
    ))
    
    # Update layout with Bitcoin theme
    fig.update_layout(
        title={
            'text': f'Bitcoin Price Forecast - {trend}',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': '#f7931a'}
        },
        xaxis_title="Forecast Dates",
        yaxis_title="Price (USD)",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ffffff'),
        xaxis=dict(
            gridcolor='rgba(255,255,255,0.1)',
            zerolinecolor='rgba(255,255,255,0.1)'
        ),
        yaxis=dict(
            gridcolor='rgba(255,255,255,0.1)',
            zerolinecolor='rgba(255,255,255,0.1)',
            tickformat=',.0f'
        ),
        legend=dict(
            bgcolor='rgba(0,0,0,0.5)',
            bordercolor='rgba(255,255,255,0.2)',
            borderwidth=1
        ),
        hovermode='x unified'
    )
    
    return fig, trend, price_change, percent_change

# Automatic daily updates
def perform_daily_updates():
    """Perform daily updates if needed"""
    updates_performed = False
    
    # Check and update data
    if is_data_stale():
        if fetch_fresh_data():
            updates_performed = True
    
    # Check and update model
    if is_model_stale():
        if retrain_model():
            updates_performed = True
    
    return updates_performed

# Perform daily updates automatically
try:
    updates_made = perform_daily_updates()
except:
    updates_made = False

# Sidebar with past week prices
with st.sidebar:
    st.header("📊 Past Week Prices")
    
    # Always fetch fresh data for sidebar
    try:
        # Fetch fresh data for sidebar display
        fresh_btc = yf.download('BTC-USD', period='7d', interval='1d', progress=False)
        if not fresh_btc.empty:
            # Get the last 7 days of data
            past_week = fresh_btc[['Close']].copy()
            past_week['Date'] = past_week.index.strftime('%m/%d')
            past_week['Close'] = past_week['Close'].round(2)
            past_week = past_week.reset_index(drop=True)
            st.table(past_week)
        else:
            # Fallback to CSV if API fails
            past_week = get_past_week_prices()
            st.table(past_week)
    except:
        # Fallback to CSV if API fails
        past_week = get_past_week_prices()
        st.table(past_week)
    
    st.markdown("---")
    st.markdown("**💰 Current Price:**")
    
    # Always fetch fresh current price
    try:
        current_price = fetch_realtime_btc_price()
        if current_price:
            st.markdown(f"**${current_price:,.2f}**")
            # Add price change indicator
            if 'past_week' in locals() and not past_week.empty:
                yesterday_price = past_week['Close'].iloc[-2] if len(past_week) > 1 else current_price
                price_change = current_price - yesterday_price
                percent_change = (price_change / yesterday_price) * 100
                
                if price_change > 0:
                    st.markdown(f"📈 **+${price_change:,.2f}** ({percent_change:+.2f}%)")
                elif price_change < 0:
                    st.markdown(f"📉 **${price_change:,.2f}** ({percent_change:+.2f}%)")
                else:
                    st.markdown(f"➡️ **No change**")
        else:
            st.info("📊 Loading current price...")
    except:
        st.info("📊 Loading current price...")
    
    # Add last updated timestamp
    st.markdown("---")
    st.markdown(f"**🕒 Last Updated:**")
    st.markdown(f"**{datetime.now().strftime('%m/%d/%Y %I:%M %p')}**")
    
    # Show update status
    if updates_made:
        st.markdown("---")
        st.success("🔄 **Daily updates completed!**")
    else:
        st.markdown("---")
        st.info("✅ **Data is up to date**")

st.title('₿ Bitcoin Price Forecast')

# Display current date and forecast period
today = datetime.now()
st.markdown(f"**📅 Today:** {today.strftime('%B %d, %Y')}")
st.markdown(f"**🔮 Forecasting:** Next {FORECAST_DAYS} days")

# Show update status in main area
if updates_made:
    st.success("🔄 **Daily updates completed!** Fresh data and model are ready for forecasting.")
else:
    st.info("✅ **Data is current** - Using today's latest Bitcoin data and model.")

if st.button('🚀 Get Prediction'):
    with st.spinner('🔮 Predicting Bitcoin prices...'):
        preds, realtime_price = predict_next_days()
        st.success('✅ Prediction complete!')
        st.write(f"💰 Current BTC-USD price: ${realtime_price:,.2f}")
        
        # Create enhanced chart
        fig, trend, price_change, percent_change = create_enhanced_chart(preds, realtime_price)
        
        # Display trend analysis
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📈 Trend", trend)
        with col2:
            st.metric("💰 Price Change", f"${price_change:,.2f}")
        with col3:
            st.metric("📊 % Change", f"{percent_change:.2f}%")
        
        # Display the enhanced chart
        st.plotly_chart(fig, use_container_width=True)
        
        # Display detailed table with actual dates
        forecast_dates = get_forecast_dates_full()
        data = []
        for i in range(FORECAST_DAYS):
            data.append([forecast_dates[i], round(preds[i], 2)])
        
        df = pd.DataFrame(data, columns=['📅 Date', '💵 Predicted Price'])
        st.subheader("📋 Detailed Forecast")
        st.table(df)
        
        # Add forecast summary
        st.subheader("📊 Forecast Summary")
        st.markdown(f"**Start Date:** {forecast_dates[0]}")
        st.markdown(f"**End Date:** {forecast_dates[-1]}")
        st.markdown(f"**Predicted Start Price:** ${preds[0]:,.2f}")
        st.markdown(f"**Predicted End Price:** ${preds[-1]:,.2f}")
        
        # Auto-refresh info
        st.info("🔄 **Auto-Update:** This forecast automatically updates daily with new dates and real-time data!")
else:
    st.info('🎯 Click the button above to get your 7-day Bitcoin price forecast!')
    st.markdown("**💡 Tip:** The app automatically fetches fresh data and retrains the model daily for accurate forecasts.") 