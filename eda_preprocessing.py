import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Load data
df = pd.read_csv("data/aapl.csv")
print(df.head())
# Convert date column to datetime
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)
# Plot closing prices
plt.figure(figsize=(10, 4))
plt.plot(df['Close'])
plt.title('Stock Closing Price')
plt.xlabel('Date')
plt.ylabel('Close Price')
plt.show()
# Save cleaned data
df.to_csv("data/cleaned_stock_data.csv")