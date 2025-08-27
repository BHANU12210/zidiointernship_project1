import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error

def run_forecast():
    try:
        # Load dataset
        df = pd.read_csv("data/aapl.csv")

        # Convert 'Date' to datetime, handle timezones
        df['Date'] = pd.to_datetime(df['Date'], utc=True, errors='coerce')
        df = df.dropna(subset=['Date', 'Close'])  # Ensure valid data
        df['Date'] = df['Date'].dt.tz_localize(None)  # Remove timezone info

        # Set index and sort
        df = df.set_index('Date')
        df = df.sort_index()

        # Ensure daily frequency
        df = df.asfreq('D')
        df['Close'] = df['Close'].fillna(method='ffill')  # Fill missing close prices

        # Train-test split
        train = df.iloc[:-30]
        test = df.iloc[-30:]

        # Fit ARIMA model
        model = ARIMA(train['Close'], order=(5, 1, 0))
        model_fit = model.fit()

        # Forecast next 30 days
        forecast = model_fit.forecast(steps=30)

        # Evaluate the forecast
        rmse = np.sqrt(mean_squared_error(test['Close'], forecast))
        mae = mean_absolute_error(test['Close'], forecast)
        print(f"✅ ARIMA Forecast - RMSE: {rmse:.4f}, MAE: {mae:.4f}")

        # Plot results
        plt.figure(figsize=(10, 5))
        plt.plot(train.index, train['Close'], label='Train')
        plt.plot(test.index, test['Close'], label='Actual')
        plt.plot(test.index, forecast, label='Forecast', color='red')
        plt.title("ARIMA Forecast - Next 30 Days")
        plt.xlabel("Date")
        plt.ylabel("Stock Price")
        plt.legend()
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"❌ Error during ARIMA forecast: {e}")

