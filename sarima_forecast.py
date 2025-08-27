import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

def run_forecast():
    try:
        df = pd.read_csv("data/aapl.csv")
        df['Date'] = pd.to_datetime(df['Date'], utc=True, errors='coerce')
        df = df.dropna(subset=['Date', 'Close'])
        df['Date'] = df['Date'].dt.tz_localize(None)

        df = df.set_index('Date')
        df = df.sort_index()
        df = df.asfreq('D')
        df['Close'] = df['Close'].fillna(method='ffill')

        train = df.iloc[:-30]
        test = df.iloc[-30:]

        model = SARIMAX(train['Close'], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12))
        model_fit = model.fit(disp=False)
        forecast = model_fit.forecast(steps=30)

        rmse = np.sqrt(mean_squared_error(test['Close'], forecast))
        mae = mean_absolute_error(test['Close'], forecast)
        print(f"✅ SARIMA Forecast - RMSE: {rmse:.4f}, MAE: {mae:.4f}")

        plt.figure(figsize=(10, 5))
        plt.plot(train.index, train['Close'], label='Train')
        plt.plot(test.index, test['Close'], label='Actual')
        plt.plot(test.index, forecast, label='Forecast', color='orange')
        plt.title("SARIMA Forecast - Next 30 Days")
        plt.xlabel("Date")
        plt.ylabel("Stock Price")
        plt.legend()
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"❌ Error during SARIMA forecast: {e}")
