# 📈 Stock Market Price Prediction

A Machine Learning based Stock Market Prediction System that uses historical stock data from Yahoo Finance and predicts the next day's stock price using a Random Forest Regressor.

## 🚀 Features

- Fetches real stock market data using Yahoo Finance
- Uses Machine Learning (Random Forest Regression)
- Predicts next-day stock price
- Displays model performance metrics
- Visualizes stock price trends with graphs
- Generates sample data when online data is unavailable

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Yahoo Finance (yfinance)

## 📂 Project Workflow

1. Enter a stock symbol (AAPL, TSLA, MSFT, etc.)
2. Download the last 6 months of stock data
3. Create lag-based features from previous 10 days
4. Train a Random Forest Regression model
5. Predict the next day's stock price
6. Display performance metrics
7. Plot stock price trends

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/stock-market-prediction.git
cd stock-market-prediction
```

Install dependencies:

```bash
pip install yfinance pandas numpy matplotlib scikit-learn requests
```

## ▶️ Run the Project

```bash
python hide.py
```

Example:

```text
Enter stock symbol: AAPL

Current Price: $210.50

Prediction:
Current: $210.50
Tomorrow: $213.10
Change: 1.24%
```

## 📊 Machine Learning Model

- Algorithm: Random Forest Regressor
- Features: Previous 10 days closing prices
- Target: Next day closing price
- Evaluation Metrics:
  - R² Score
  - Mean Squared Error

## 📈 Output

- Current Stock Price
- Predicted Next-Day Price
- Percentage Change
- Stock Price Visualization Graph

## 🔮 Future Improvements

- LSTM Deep Learning Model
- Real-Time Market Dashboard
- Multiple Stock Comparison
- News Sentiment Analysis
- Buy/Sell Recommendations

## 👨‍💻 Author

Prince Chaurasiya

## 📄 License

MIT License
