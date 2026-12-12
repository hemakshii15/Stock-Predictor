# Stock Direction Predictor

A Streamlit web app that predicts whether a stock's price will be higher in 5 trading days,
backtests the idea against buy-and-hold, and gives a signal for the latest trading day.

The user enters a **stock ticker** and a **start date**. Everything else is automatic.

> Educational project. Not financial advice.

## Files

| File | Purpose |
|---|---|
| `app.py` | The web page (inputs and results) |
| `stock_model.py` | Data download, features, models, backtest, signal |
| `requirements.txt` | Libraries to install |

## Run on your computer

```
pip install -r requirements.txt
streamlit run app.py
```
Your browser opens at http://localhost:8501.

## Deploy for free (Streamlit Community Cloud)

1. Create a GitHub repository and upload the three files above.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick your repository, and set the main file to `app.py`.
4. Click **Deploy**. You get a public link to share.

## How it works

1. Download daily prices with `yfinance`.
2. Build 14 indicators (trend, momentum, volatility, volume).
3. Train Logistic Regression, Random Forest and XGBoost to predict "price higher in 5 days?".
4. Test on the most recent 20% of dates (time-based split, no data leakage).
5. Backtest: hold when the model says UP, cash otherwise, 0.1% cost per trade.
6. Retrain on all history and output the latest signal.

## Limitations

- Markets are noisy; accuracy only slightly above the baseline is normal.
- Past results do not guarantee future results.
- Uses price and volume only (no news or fundamentals).
