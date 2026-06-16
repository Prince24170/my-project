import yfinance as yf  
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import datetime
import requests

warnings.filterwarnings('ignore')

# Session setup
session = requests.Session()
session.headers['User-Agent'] = 'Mozilla/5.0'


# ------------------ DATA FETCH ------------------
def get_stock_data(symbol):
    print(f"📥 Downloading {symbol}...", end=" ")
    try:
        df = yf.download(symbol, period="6mo", progress=False)

        if df.empty:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period="6mo")

        if df.empty:
            print("❌ No data")
            return None

        print("✅ Success")
        return df

    except Exception as e:
        print(f"❌ Error: {str(e)[:30]}")
        return None


# ------------------ SAMPLE DATA ------------------
def create_sample_data(symbol):
    np.random.seed(hash(symbol) % 1000)

    base_prices = {
        'AAPL': 175, 'GOOGL': 140, 'MSFT': 380, 'TSLA': 200,
        'AMZN': 170, 'META': 450, 'NVDA': 850
    }

    base = base_prices.get(symbol, 100)

    dates = pd.date_range(end=datetime.datetime.now(), periods=180)

    changes = np.random.normal(0, 2, 180)
    prices = base + np.cumsum(changes)

    return pd.DataFrame({'Close': prices}, index=dates)


# ------------------ MAIN ------------------
print("=" * 60)
stock = input("Enter stock symbol: ").upper()

df = get_stock_data(stock)

if df is None:
    df = create_sample_data(stock)

# Fix Close column
data = df[['Close']].copy()
data['Close'] = data['Close'].astype(float)

# Summary
current_price = float(data['Close'].iloc[-1])
print(f"Current Price: ${current_price:.2f}")

# ------------------ FEATURES ------------------
for i in range(1, 11):
    data[f'Day_{-i}'] = data['Close'].shift(i)

data['Target'] = data['Close'].shift(-1)
data.dropna(inplace=True)

X = data[[f'Day_{-i}' for i in range(1, 11)]]
y = data['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ------------------ MODEL ------------------
model = RandomForestRegressor(n_estimators=100, max_depth=10)
model.fit(X_train, y_train)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# ------------------ METRICS ------------------
print("\nModel Performance:")

print("Train R2:", r2_score(y_train, train_pred))
print("Test R2 :", r2_score(y_test, test_pred))

# ------------------ PREDICTION ------------------
last_sequence = X.iloc[-1:].values

tomorrow_price = float(model.predict(last_sequence)[0])

change = tomorrow_price - current_price
percent = (change / current_price) * 100

print("\nPrediction:")
print(f"Current: ${current_price:.2f}")
print(f"Tomorrow: ${tomorrow_price:.2f}")
print(f"Change: {percent:.2f}%")

# ------------------ PLOT ------------------
plt.figure(figsize=(10, 5))
plt.plot(data.index, data['Close'], label="Price")
plt.title(stock + " Stock Price")
plt.legend()
plt.show()
