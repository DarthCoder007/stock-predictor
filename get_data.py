import yfinance as yf
import pandas as pd
import datetime

def get_stock_data(ticker, start="2015-01-01", end=None):
    """
    Downloads historical stock data using yfinance.
    Auto-adjusts for splits/dividends and ensures single-level columns.
    """
    if end is None:
        end = datetime.datetime.today().strftime('%Y-%m-%d')

    print(f"📥 Fetching data for {ticker} from {start} to {end}")
    data = yf.download(ticker, start=start, end=end, auto_adjust=True)

    # Flatten multi-index columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    if "Close" not in data.columns or data.empty:
        print("⚠️ No 'Close' data found.")
        return pd.DataFrame()

    # Ensure 'Close' is a Series
    if isinstance(data["Close"], pd.DataFrame):
        data["Close"] = data["Close"].iloc[:, 0]

    data.dropna(inplace=True)
    print("✅ Data downloaded successfully.")
    return data


def run_multiple_predictions(tickers):
    """
    Trains one model per ticker and prints its 5-day return probabilities.
    Returns a dict of {ticker: class probabilities}.
    """
    # Imported here to avoid circular imports
    from features import add_indicators
    from label_data import add_target
    from train_model import train_bucket_classifier

    results = {}
    for ticker in tickers:
        print(f"\n🔍 Testing {ticker}...")

        try:
            df = get_stock_data(ticker)
            if df.empty:
                print(f"⚠️ No data for {ticker}, skipping.")
                continue

            df = add_indicators(df)
            # Take the newest row before labelling: add_target drops the last
            # 5 days because their forward return is not known yet.
            latest = df[["RSI", "MACD", "BB_Width"]].iloc[[-1]]

            model = train_bucket_classifier(add_target(df), show_report=False)
            probs = model.predict_proba(latest)[0]
            results[ticker] = probs

            print(f"📈 Probability Distribution for {ticker}:")
            for label, p in zip(model.classes_, probs):
                print(f"  Bin {label}: {p:.2%}")

        except Exception as e:
            print(f"❌ Error with {ticker}: {e}")

    return results


if __name__ == "__main__":
    # Read tickers from file
    with open("top100_midas_stocks.txt", "r") as f:
        run_multiple_predictions([line.strip() for line in f if line.strip()])
