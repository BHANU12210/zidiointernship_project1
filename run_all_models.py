import arima_forecast
import sarima_forecast
import prophet_forecast
import lstm_forecast

# Run each forecasting model
print("Running ARIMA forecast...")
arima_forecast.run_forecast()

print("Running SARIMA forecast...")
sarima_forecast.run_forecast()

print("Running Prophet forecast...")
prophet_forecast.run_forecast()

print("Running LSTM forecast...")
lstm_forecast.run_forecast()

print("All models executed.")
