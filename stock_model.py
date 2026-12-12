"""
stock_model.py
--------------
All the "brain" of the project: download data, build features, train models,
backtest, and produce today's signal. There is NO screen/UI code in this file,
so it can be tested on its own and reused by app.py.

For education only. This is not financial advice.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ------------------------------------------------------------
# SETTINGS (change these to change how the project behaves)
# ------------------------------------------------------------
PREDICTION_DAYS = 5          # predict if the price is higher this many trading days ahead
TEST_SIZE = 0.2              # last 20% of dates are kept aside for testing
TRADING_COST = 0.001         # 0.1% cost every time the strategy buys or sells
RANDOM_SEED = 42             # makes results repeatable
BUY_THRESHOLD = 0.55         # average chance of UP at or above this -> "UP"
SELL_THRESHOLD = 0.45        # average chance of UP at or below this -> "DOWN"
MIN_ROWS_NEEDED = 400        # minimum usable days of data to train properly
TRADING_DAYS_PER_YEAR = 252


class StockAnalysisError(Exception):
    """Raised with a friendly message when something goes wrong (bad ticker, too little data...)."""


# ------------------------------------------------------------
# STEP 1: GET THE DATA
# ------------------------------------------------------------
def make_sample_price_data(start_date):
    """Create fake price data. Used only to test the app without internet."""
    random_generator = np.random.default_rng(RANDOM_SEED)
    number_of_days = 1500
    dates = pd.bdate_range(start=start_date, periods=number_of_days)
    close_price = 1000 * np.exp(np.cumsum(random_generator.normal(0.0004, 0.015, number_of_days)))
    return pd.DataFrame({
        "Open": close_price * (1 + random_generator.normal(0, 0.003, number_of_days)),
        "High": close_price * 1.01,
        "Low": close_price * 0.99,
        "Close": close_price,
        "Volume": random_generator.integers(1_000_000, 5_000_000, number_of_days),
    }, index=dates)


def download_price_data(ticker, start_date, use_sample_data=False):
    """Download daily Open/High/Low/Close/Volume for a stock from Yahoo Finance."""
    if use_sample_data:
        return make_sample_price_data(start_date)

    try:
        import yfinance as yf
        price_table = yf.download(ticker, start=str(start_date),
                                  auto_adjust=True, progress=False)
    except Exception as error:
        raise StockAnalysisError(f"Could not download data: {error}")

    if price_table is None or price_table.empty:
        raise StockAnalysisError(
            f"No data found for '{ticker}'. Check the ticker symbol "
            f"(Indian NSE stocks end with .NS, for example TCS.NS) and your internet connection."
        )

    # Newer yfinance versions return two-level column names; keep only the first level
    if isinstance(price_table.columns, pd.MultiIndex):
        price_table.columns = price_table.columns.get_level_values(0)

    needed_columns = ["Open", "High", "Low", "Close", "Volume"]
    missing_columns = [name for name in needed_columns if name not in price_table.columns]
    if missing_columns:
        raise StockAnalysisError(f"Downloaded data is missing columns: {missing_columns}")

    return price_table[needed_columns].dropna()


# ------------------------------------------------------------
# STEP 2: CREATE FEATURES (numbers that describe each day)
# Every feature uses only today's and past data, never the future.
# ------------------------------------------------------------
def create_features(price_table):
    close_price = price_table["Close"]
    high_price = price_table["High"]
    low_price = price_table["Low"]
    volume = price_table["Volume"]
    daily_return = close_price.pct_change()

    features = pd.DataFrame(index=price_table.index)

    # How much the price changed recently
    features["return_1_day"] = daily_return
    features["return_5_days"] = close_price.pct_change(5)
    features["return_10_days"] = close_price.pct_change(10)

    # Is the price above or below its recent average? (trend)
    for window in (10, 20, 50):
        features[f"price_vs_avg_{window}_days"] = close_price / close_price.rolling(window).mean() - 1

    # RSI: 0-100 score of how strongly the price rose recently
    price_change = close_price.diff()
    average_gain = price_change.clip(lower=0).rolling(14).mean()
    average_loss = (-price_change.clip(upper=0)).rolling(14).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    features["rsi_14_days"] = 100 - 100 / (1 + relative_strength)

    # MACD histogram: is upward or downward momentum building?
    fast_average = close_price.ewm(span=12, adjust=False).mean()
    slow_average = close_price.ewm(span=26, adjust=False).mean()
    macd_line = fast_average - slow_average
    macd_signal_line = macd_line.ewm(span=9, adjust=False).mean()
    features["macd_histogram"] = (macd_line - macd_signal_line) / close_price

    # How jumpy has the price been?
    features["volatility_10_days"] = daily_return.rolling(10).std()
    features["volatility_20_days"] = daily_return.rolling(20).std()

    # Where is the price inside its normal 20-day range? (Bollinger position)
    average_20_days = close_price.rolling(20).mean()
    spread_20_days = close_price.rolling(20).std()
    features["bollinger_position"] = (close_price - average_20_days) / (2 * spread_20_days.replace(0, np.nan))

    # Trading activity
    features["volume_change"] = volume.pct_change()
    features["volume_vs_avg_20_days"] = volume / volume.rolling(20).mean()
    features["daily_price_range"] = (high_price - low_price) / close_price

    return features.replace([np.inf, -np.inf], np.nan)


# ------------------------------------------------------------
# STEP 3: CREATE THE ANSWER KEY (did the price go up?)
# ------------------------------------------------------------
def create_labelled_data(price_table):
    """Return (table with features + answer, list of feature names)."""
    features = create_features(price_table)
    labelled_data = features.copy()

    close_price = price_table["Close"]
    labelled_data["future_return"] = close_price.shift(-PREDICTION_DAYS) / close_price - 1
    labelled_data["next_day_return"] = close_price.pct_change().shift(-1)  # used only in the backtest

    # Remove incomplete rows BEFORE making the answer column
    # (a missing value would otherwise be wrongly turned into "price did not go up")
    labelled_data = labelled_data.dropna()
    labelled_data["price_goes_up"] = (labelled_data["future_return"] > 0).astype(int)

    return labelled_data, list(features.columns)


# ------------------------------------------------------------
# STEP 4: SPLIT INTO TRAIN (past) AND TEST (future)
# ------------------------------------------------------------
def split_train_test(labelled_data):
    split_position = int(len(labelled_data) * (1 - TEST_SIZE))
    # Leave a gap of PREDICTION_DAYS rows so training answers do not overlap the test period
    train_data = labelled_data.iloc[: split_position - PREDICTION_DAYS]
    test_data = labelled_data.iloc[split_position:]
    if train_data.index.max() >= test_data.index.min():
        raise StockAnalysisError("Train and test dates overlap. This should never happen.")
    return train_data, test_data


# ------------------------------------------------------------
# STEP 5: THE MODELS
# ------------------------------------------------------------
def build_models():
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=20,
            random_state=RANDOM_SEED, n_jobs=-1),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=RANDOM_SEED)
    return models


# ------------------------------------------------------------
# STEP 6: BACKTEST (would this strategy have made money?)
# Rule: if the model predicts UP at the close of a day, hold the stock the
# next day. Otherwise stay in cash. A small cost is paid on every buy/sell.
# ------------------------------------------------------------
def run_backtest(test_data, predictions):
    position = pd.Series(predictions, index=test_data.index)   # 1 = holding stock, 0 = cash
    trades_made = position.diff().abs().fillna(position.abs())  # 1 when we buy or sell
    strategy_daily_return = position * test_data["next_day_return"] - trades_made * TRADING_COST
    buy_and_hold_daily_return = test_data["next_day_return"]
    return strategy_daily_return, buy_and_hold_daily_return


def calculate_performance(daily_returns):
    growth = (1 + daily_returns).cumprod()
    total_return = growth.iloc[-1] - 1
    daily_volatility = daily_returns.std()
    sharpe_ratio = (daily_returns.mean() / daily_volatility * np.sqrt(TRADING_DAYS_PER_YEAR)
                    if daily_volatility > 0 else 0.0)
    worst_drop = (growth / growth.cummax() - 1).min()
    return {
        "total_return_%": round(total_return * 100, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "max_drawdown_%": round(worst_drop * 100, 2),
    }


# ------------------------------------------------------------
# STEP 7: TODAY'S SIGNAL
# Retrain on ALL history, then predict for the most recent trading day.
# ------------------------------------------------------------
def predict_latest_signal(price_table, labelled_data, feature_names):
    latest_features = create_features(price_table)[feature_names].iloc[[-1]]
    if latest_features.isna().values.any():
        raise StockAnalysisError("Not enough recent history to compute today's signal.")
    latest_date = latest_features.index[0].date()

    all_features = labelled_data[feature_names]
    all_answers = labelled_data["price_goes_up"]

    chance_of_up = {}
    for model_name, model in build_models().items():
        model.fit(all_features, all_answers)
        chance_of_up[model_name] = float(model.predict_proba(latest_features)[0, 1])

    model_probabilities = pd.Series(chance_of_up, name="chance_price_goes_up")
    average_probability = float(model_probabilities.mean())

    if average_probability >= BUY_THRESHOLD:
        verdict = "UP (bullish)"
    elif average_probability <= SELL_THRESHOLD:
        verdict = "DOWN (bearish)"
    else:
        verdict = "NEUTRAL (no clear signal)"

    return latest_date, model_probabilities, average_probability, verdict


# ------------------------------------------------------------
# RUN EVERYTHING (this is the one function the app calls)
# ------------------------------------------------------------
@dataclass
class AnalysisResult:
    ticker: str
    used_sample_data: bool
    price_table: pd.DataFrame
    total_days_of_data: int
    test_start_date: object
    test_end_date: object
    baseline_accuracy: float
    accuracy_table: pd.DataFrame
    performance_table: pd.DataFrame
    growth_curves: pd.DataFrame
    feature_importance: pd.Series
    signal_date: object
    model_probabilities: pd.Series
    average_probability: float
    signal_verdict: str


def run_full_analysis(ticker, start_date, use_sample_data=False):
    price_table = download_price_data(ticker, start_date, use_sample_data)

    labelled_data, feature_names = create_labelled_data(price_table)
    if len(labelled_data) < MIN_ROWS_NEEDED:
        raise StockAnalysisError(
            f"Only {len(labelled_data)} usable days of data found, but at least "
            f"{MIN_ROWS_NEEDED} are needed. Choose an earlier start date or a stock with a longer history."
        )

    train_data, test_data = split_train_test(labelled_data)
    train_features, train_answers = train_data[feature_names], train_data["price_goes_up"]
    test_features, test_answers = test_data[feature_names], test_data["price_goes_up"]

    # Accuracy you would get by always guessing the more common outcome
    baseline_accuracy = max(test_answers.mean(), 1 - test_answers.mean())

    accuracy_rows = []
    performance_rows = {}
    growth_curves = {}
    trained_models = {}

    for model_name, model in build_models().items():
        model.fit(train_features, train_answers)
        predictions = model.predict(test_features)
        trained_models[model_name] = model

        accuracy_rows.append({
            "model": model_name,
            "accuracy_%": round(accuracy_score(test_answers, predictions) * 100, 1),
            "precision_%": round(precision_score(test_answers, predictions, zero_division=0) * 100, 1),
            "recall_%": round(recall_score(test_answers, predictions, zero_division=0) * 100, 1),
            "f1_score_%": round(f1_score(test_answers, predictions, zero_division=0) * 100, 1),
        })

        strategy_returns, buy_and_hold_returns = run_backtest(test_data, predictions)
        performance_rows[model_name] = calculate_performance(strategy_returns)
        growth_curves[model_name] = (1 + strategy_returns).cumprod()

    performance_rows["Buy & Hold"] = calculate_performance(buy_and_hold_returns)
    growth_curves["Buy & Hold"] = (1 + buy_and_hold_returns).cumprod()

    feature_importance = pd.Series(
        trained_models["Random Forest"].feature_importances_,
        index=feature_names).sort_values(ascending=False)

    signal_date, model_probabilities, average_probability, verdict = predict_latest_signal(
        price_table, labelled_data, feature_names)

    return AnalysisResult(
        ticker=ticker,
        used_sample_data=use_sample_data,
        price_table=price_table,
        total_days_of_data=len(price_table),
        test_start_date=test_data.index.min().date(),
        test_end_date=test_data.index.max().date(),
        baseline_accuracy=round(baseline_accuracy * 100, 1),
        accuracy_table=pd.DataFrame(accuracy_rows).set_index("model"),
        performance_table=pd.DataFrame(performance_rows).T,
        growth_curves=pd.DataFrame(growth_curves),
        feature_importance=feature_importance,
        signal_date=signal_date,
        model_probabilities=model_probabilities,
        average_probability=average_probability,
        signal_verdict=verdict,
    )
