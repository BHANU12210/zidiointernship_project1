import os
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
from datetime import timedelta

def run_forecast():
    try:
        df = pd.read_csv("data/aapl.csv")

        # Convert and clean date and close columns
        df.columns = [col.lower() for col in df.columns]
        if 'date' not in df.columns or 'close' not in df.columns:
            raise ValueError("Missing required columns: 'date' and 'close'")

        df['date'] = pd.to_datetime(df['date'], utc=True, errors='coerce')
        df = df.dropna(subset=['date', 'close'])
        df['date'] = df['date'].dt.tz_localize(None)
        df = df.sort_values(by='date')

        # Prepare for Prophet
        df_prophet = df[['date', 'close']].rename(columns={'date': 'ds', 'close': 'y'})
        model = Prophet(daily_seasonality=True)
        model.fit(df_prophet)

        # Forecast future 30 days
        future = model.make_future_dataframe(periods=30)
        forecast = model.predict(future)

        # Evaluate using only overlapping part
        merged = pd.merge(forecast, df_prophet, on='ds', how='inner')
        rmse = np.sqrt(mean_squared_error(merged['y'], merged['yhat']))
        mae = mean_absolute_error(merged['y'], merged['yhat'])
        print(f"✅ Prophet Forecast - RMSE: {rmse:.2f}, MAE: {mae:.2f}")

        # Plot: Forecast vs Actual
        fig1 = model.plot(forecast)
        plt.scatter(df_prophet['ds'], df_prophet['y'], color='black', s=10, label='Actual')
        plt.title("Prophet Forecast vs Actual")
        plt.legend()
        plt.tight_layout()
        plt.show()

        # Plot: Last 100 + Next 30
        last_100 = df_prophet.tail(100)
        next_30 = forecast.tail(30)

        plt.figure(figsize=(12, 6))
        plt.plot(last_100['ds'], last_100['y'], label='Last 100 Real Prices')
        plt.plot(next_30['ds'], next_30['yhat'], label='Prophet Forecast (Next 30)', color='green')
        plt.xlabel("Date")
        plt.ylabel("Stock Price")
        plt.title("Next 30-Day Prophet Forecast")
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"❌ Error during Prophet forecast: {e}")
