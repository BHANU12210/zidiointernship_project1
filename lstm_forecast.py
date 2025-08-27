import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def run_forecast():
    try:
        # Load data
        df = pd.read_csv("data/aapl.csv")
        df['Date'] = pd.to_datetime(df['Date'], utc=True, errors='coerce')
        df = df.dropna(subset=['Date', 'Close'])
        df['Date'] = df['Date'].dt.tz_localize(None)
        df = df.sort_values('Date')

        # Use only Close prices
        data = df[['Close']]
        dataset = data.values

        # Normalize data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(dataset)

        # Sequence generator: last 60 -> next 1
        X, y = [], []
        for i in range(60, len(scaled_data) - 30):
            X.append(scaled_data[i - 60:i])
            y.append(scaled_data[i])

        X, y = np.array(X), np.array(y)

        # Train-test split
        split_index = int(len(X) * 0.9)
        X_train, y_train = X[:split_index], y[:split_index]
        X_test, y_test = X[split_index:], y[split_index:]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

        # Predict last 30 days
        last_60 = scaled_data[-60:]
        X_input = []
        for i in range(30):
            X_seq = last_60[-60:].reshape(1, 60, 1)
            pred = model.predict(X_seq, verbose=0)
            last_60 = np.append(last_60, pred, axis=0)
            X_input.append(pred)

        forecast_scaled = np.array(X_input).reshape(-1, 1)
        forecast = scaler.inverse_transform(forecast_scaled)

        # Evaluate on test set
        y_pred = model.predict(X_test, verbose=0)
        y_test_inv = scaler.inverse_transform(y_test)
        y_pred_inv = scaler.inverse_transform(y_pred)

        rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
        mae = mean_absolute_error(y_test_inv, y_pred_inv)
        print(f"✅ LSTM Evaluation:\nRMSE: {rmse:.4f}\nMAE : {mae:.4f}")

        # Plot forecast
        last_100_dates = df['Date'].values[-100:]
        last_100_prices = df['Close'].values[-100:]

        future_dates = pd.date_range(start=df['Date'].iloc[-1] + pd.Timedelta(days=1), periods=30)

        plt.figure(figsize=(12, 6))
        plt.plot(last_100_dates, last_100_prices, label='Last 100 Real Prices')
        plt.plot(future_dates, forecast, label='LSTM Forecast (Next 30)', color='green')
        plt.xlabel("Date")
        plt.ylabel("Stock Price")
        plt.title("LSTM Forecast - Future 30 Days")
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"❌ Error during LSTM forecast: {e}")

