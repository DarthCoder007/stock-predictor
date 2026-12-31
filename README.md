# 📈 Stock Predictor

A machine learning tool that estimates the **probability distribution of short-term (5-day) stock returns** using historical prices and technical indicators.

Instead of predicting a single price, the model classifies future returns into buckets (e.g. negative / neutral / positive) and outputs a probability for each, which can then be used to screen and rank stocks.

## 🚀 Features

- Downloads historical price data with `yfinance`
- Engineers technical features (RSI, MACD, Bollinger Bands) with `ta`
- Labels each day by its forward return bucket
- Trains a Random Forest classifier that outputs class probabilities
- Runs batch predictions over a list of tickers and ranks them by top bucket and confidence
- Simulates forward return expectations

## 📐 Method & Limitations

- **Why a distribution:** in risk work the shape of possible outcomes matters more than a single price forecast
- **Return buckets (5 days):** below -5%, -5% to 0%, 0% to 3%, 3% to 6%, 6% to 10%, above 10%
- **No look-ahead in the split:** training data always comes before test data (`shuffle=False`)
- **Known limits:** only three technical features, no transaction costs, probabilities are raw Random Forest outputs (not calibrated), and weekly moves below -20% or above +50% are left out of training, so tail risk is understated

## 🧠 Tech Stack

Python 3 · pandas · numpy · scikit-learn · yfinance · ta · matplotlib

## 📁 Project Structure

| File | Description |
|------|-------------|
| `get_data.py` | Downloads historical price data, trains per ticker and runs predictions for multiple tickers |
| `features.py` | Adds technical indicators used as model features |
| `label_data.py` | Labels each data point by its forward return bucket |
| `train_model.py` | Trains and evaluates the classifier |
| `simulate_forward.py` | Simulates forward return probabilities |
| `screener.py` | Screens and ranks stocks by predicted probabilities |
| `test_run.py` | Example run on a few tickers (AAPL, KO, AMD, GOOGL, TSLA) |
| `top100_midas_stocks.txt` | Ticker list used for screening |

## 🧪 Getting Started

```bash
pip install -r requirements.txt
python test_run.py
```

## ⚠️ Disclaimer

This project is for educational and experimental purposes only and does not constitute financial advice.

## © License

Copyright © 2026 Necati Mehmet Yerdelen. **All rights reserved.**

This code is published for portfolio and review purposes only. No permission is granted to use, copy, modify or distribute it without the author's prior written consent.
