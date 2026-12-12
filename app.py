"""
app.py
------
The web page (built with Streamlit). It asks the user for a stock ticker and a
start date, calls stock_model.run_full_analysis(), and shows the results.

Run locally:   streamlit run app.py
"""

import datetime as dt

import pandas as pd
import streamlit as st

from stock_model import PREDICTION_DAYS, StockAnalysisError, run_full_analysis

st.set_page_config(page_title="Stock Direction Predictor", page_icon="📈", layout="wide")


# Cache results for 1 hour so repeating the same inputs is instant
@st.cache_data(show_spinner=False, ttl=3600)
def run_cached_analysis(ticker, start_date, use_sample_data):
    return run_full_analysis(ticker, start_date, use_sample_data)


# ------------------------------------------------------------
# PAGE HEADER
# ------------------------------------------------------------
st.title("📈 Stock Direction Predictor")
st.caption(
    f"Predicts whether a stock's price will be higher in {PREDICTION_DAYS} trading days, "
    "and tests the idea against simply buying and holding. "
    "Educational project, not financial advice."
)

# ------------------------------------------------------------
# USER INPUTS (sidebar)
# ------------------------------------------------------------
today = dt.date.today()
latest_allowed_start_date = today - dt.timedelta(days=3 * 365)   # need enough history to train

with st.sidebar:
    st.header("Your inputs")
    with st.form("input_form"):
        ticker_text = st.text_input(
            "Stock ticker",
            value="RELIANCE.NS",
            help="Indian NSE stocks end with .NS (TCS.NS, INFY.NS). "
                 "BSE stocks end with .BO. US stocks need no ending (AAPL, MSFT).",
        )
        start_date = st.date_input(
            "Start date for historical data",
            value=dt.date(2018, 1, 1),
            min_value=dt.date(2000, 1, 1),
            max_value=latest_allowed_start_date,
            help="Older start dates give the models more history to learn from "
                 "(at least 3 years is needed).",
        )
        use_sample_data = st.checkbox(
            "Use sample (fake) data",
            value=False,
            help="Only for testing the app without internet. Results are meaningless.",
        )
        run_clicked = st.form_submit_button("Run analysis", type="primary")

# ------------------------------------------------------------
# RUN THE ANALYSIS WHEN THE BUTTON IS CLICKED
# ------------------------------------------------------------
if run_clicked:
    ticker = ticker_text.strip().upper()
    if not ticker and not use_sample_data:
        st.error("Please type a stock ticker, for example RELIANCE.NS")
    else:
        try:
            with st.spinner("Downloading data and training models (10-30 seconds)..."):
                st.session_state["analysis_result"] = run_cached_analysis(
                    ticker or "SAMPLE", start_date, use_sample_data)
        except StockAnalysisError as error:
            st.session_state.pop("analysis_result", None)
            st.error(str(error))
        except Exception as error:
            st.session_state.pop("analysis_result", None)
            st.error(f"Something unexpected went wrong: {error}")

analysis = st.session_state.get("analysis_result")

if analysis is None:
    st.info("👈 Enter a stock ticker and start date in the sidebar, then click **Run analysis**.")
    st.stop()

# ------------------------------------------------------------
# SHOW THE RESULTS
# ------------------------------------------------------------
if analysis.used_sample_data:
    st.warning("You are viewing SAMPLE (fake) data. These results are not about a real stock.")

st.subheader(f"Signal for {analysis.ticker}")

verdict = analysis.signal_verdict
if verdict.startswith("UP"):
    st.success(f"**{verdict}**: the models lean towards the price being higher in {PREDICTION_DAYS} trading days.")
elif verdict.startswith("DOWN"):
    st.error(f"**{verdict}**: the models lean towards the price being lower in {PREDICTION_DAYS} trading days.")
else:
    st.info(f"**{verdict}**: the models are not confident either way. Treat this as 'no signal'.")

metric_left, metric_middle, metric_right = st.columns(3)
metric_left.metric("Overall signal", verdict.split(" (")[0])
metric_middle.metric(f"Chance price is higher in {PREDICTION_DAYS} days",
                     f"{analysis.average_probability:.1%}")
metric_right.metric("Based on data up to", str(analysis.signal_date))

probability_table = (analysis.model_probabilities * 100).round(1).to_frame("chance_price_goes_up_%")
st.write("**What each model says**")
st.dataframe(probability_table)

tab_backtest, tab_accuracy, tab_features, tab_prices, tab_about = st.tabs(
    ["Backtest", "Model accuracy", "Feature importance", "Price history", "How it works"])

with tab_backtest:
    st.write(
        f"Test period: **{analysis.test_start_date}** to **{analysis.test_end_date}** "
        "(dates the models never saw during training). "
        "The chart shows how 1 unit of money would have grown after trading costs."
    )
    st.line_chart(analysis.growth_curves)
    st.dataframe(analysis.performance_table)

    buy_and_hold_return = analysis.performance_table.loc["Buy & Hold", "total_return_%"]
    models_that_won = [
        name for name in analysis.performance_table.index
        if name != "Buy & Hold" and analysis.performance_table.loc[name, "total_return_%"] > buy_and_hold_return
    ]
    if models_that_won:
        st.success("Beat buy-and-hold in this test period: " + ", ".join(models_that_won)
                   + ". One test period is not proof it will keep working.")
    else:
        st.warning("No model beat simple buy-and-hold in this test period. "
                   "Treat today's signal with caution.")

with tab_accuracy:
    st.write(f"If you always guessed the more common outcome, you would be right "
             f"**{analysis.baseline_accuracy}%** of the time. A model is only useful if it clearly beats this.")
    st.dataframe(analysis.accuracy_table)

with tab_features:
    st.write("Which indicators the Random Forest model relied on most (higher = more important).")
    st.bar_chart(analysis.feature_importance)

with tab_prices:
    st.write(f"Closing price history ({analysis.total_days_of_data} trading days downloaded).")
    st.line_chart(analysis.price_table["Close"])

with tab_about:
    st.markdown(f"""
**What the app does**
1. Downloads daily prices from Yahoo Finance for your ticker and start date.
2. Creates 14 indicators (trend, momentum, volatility, volume) for every day.
3. Teaches three models (Logistic Regression, Random Forest, XGBoost) to predict whether the price will be higher {PREDICTION_DAYS} trading days later.
4. Tests them on the most recent 20% of dates, which they never saw while learning.
5. Backtests a simple rule: hold the stock when the model says UP, stay in cash otherwise, with a 0.1% cost on each trade.
6. Retrains on all history and gives a signal for the latest trading day.

**Limits to keep in mind**
- Markets are noisy. Accuracy only slightly above the baseline is normal.
- Past performance does not guarantee future results.
- The models use price and volume only, not news, earnings or the economy.
- This is a learning project, not financial advice.
""")
