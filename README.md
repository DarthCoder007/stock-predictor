# 📈 Stock Predictor

A machine learning tool that estimates the **probability distribution of short-term (5-day) stock returns** using historical prices and technical indicators.

Instead of predicting a single price, the model classifies future returns into buckets (e.g. negative / neutral / positive) and outputs calibrated probabilities for each, which can then be used to screen and rank stocks.

## 🚀 Features

- Downloads historical price data with `yfinance`
- Engineers technical features (RSI, MACD, Bollinger Bands) with `ta`
- Labels each day by its forward return bucket
- Trains a Random Forest classifier that outputs class probabilities
- Runs batch predictions over a list of tickers and ranks them by top bucket and confidence
- Simulates forward return expectations

## 🧠 Tech Stack

Python 3 · pandas · numpy · scikit-learn · yfinance · ta · matplotlib

## 📁 Project Structure

| File | Description |
|------|-------------|
| `get_data.py` | Downloads historical price data and runs predictions for multiple tickers |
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
