import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

st.set_page_config(page_title="Stock Price Prediction", page_icon="📈", layout="wide")
st.title("📈 Stock Price Prediction using LSTM and ARIMA")
st.write("A time-series forecasting project comparing a statistical ARIMA model with an LSTM neural network.")
st.warning("Educational demonstration only. Forecasts are uncertain and are not investment advice.")

with st.sidebar:
    st.header("Experiment settings")
    ticker = st.text_input("Stock ticker", "AAPL").strip().upper()
    period = st.selectbox("Historical data period", ["2y", "5y", "10y"], index=1)
    window = st.slider("LSTM look-back window (trading days)", 20, 120, 60, 5)
    epochs = st.slider("Training epochs", 5, 60, 20, 5)
    run = st.button("Run forecasting experiment", type="primary", use_container_width=True)

def metrics(actual, pred):
    actual, pred = np.asarray(actual).ravel(), np.asarray(pred).ravel()
    mape = np.mean(np.abs((actual - pred) / np.maximum(np.abs(actual), 1e-8))) * 100
    return {"MAE": mean_absolute_error(actual, pred),
            "RMSE": np.sqrt(mean_squared_error(actual, pred)), "MAPE (%)": mape}

if run:
    try:
        with st.spinner("Downloading data and training models..."):
            raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if raw.empty or "Close" not in raw:
                raise ValueError("No closing-price data found. Check the ticker and connection.")
            prices = raw[["Close"]].dropna()
            if len(prices) < 150:
                raise ValueError("Not enough observations. Select a longer period.")

            split = int(len(prices) * 0.8)
            train, test = prices.iloc[:split], prices.iloc[split:]
            if len(test) <= window:
                raise ValueError("Test set is too short for this look-back window.")

            # ARIMA is fitted only on the training period.
            arima = ARIMA(train["Close"].to_numpy(dtype=float), order=(5, 1, 0)).fit()
            arima_pred = np.asarray(arima.forecast(steps=len(test)))

            # Fit scaler on training data only to avoid test-set leakage.
            scaler = MinMaxScaler()
            train_scaled = scaler.fit_transform(train[["Close"]])
            all_scaled = scaler.transform(prices[["Close"]])

            def sequences(arr, n):
                X, y = [], []
                for i in range(n, len(arr)):
                    X.append(arr[i-n:i, 0])
                    y.append(arr[i, 0])
                return np.asarray(X), np.asarray(y)

            X_train, y_train = sequences(train_scaled, window)
            test_context = all_scaled[split-window:]
            X_test, _ = sequences(test_context, window)
            X_train = X_train.reshape((-1, window, 1))
            X_test = X_test.reshape((-1, window, 1))

            model = Sequential([
                LSTM(50, return_sequences=True, input_shape=(window, 1)),
                Dropout(0.2), LSTM(50), Dropout(0.2), Dense(1)
            ])
            model.compile(optimizer="adam", loss="mean_squared_error")
            model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=0,
                      callbacks=[EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)])
            lstm_pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
            actual = test["Close"].to_numpy()
            if len(lstm_pred) != len(actual):
                raise ValueError("Prediction and test lengths do not match.")

            st.session_state["result"] = {
                "ticker": ticker, "prices": prices, "dates": test.index,
                "actual": actual, "arima": arima_pred, "lstm": lstm_pred,
                "metrics": pd.DataFrame({"ARIMA": metrics(actual, arima_pred),
                                         "LSTM": metrics(actual, lstm_pred)}).T
            }
        st.success("Experiment completed.")
    except Exception as e:
        st.error(f"Experiment failed: {e}")
        st.info("For TensorFlow compatibility, Python 3.10–3.12 is recommended.")

r = st.session_state.get("result")
if r:
    st.subheader(f"Results for {r['ticker']}")
    a, b, c = st.columns(3)
    a.metric("Historical observations", f"{len(r['prices']):,}")
    b.metric("Training observations", f"{int(len(r['prices'])*0.8):,}")
    c.metric("Test observations", f"{len(r['actual']):,}")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r["prices"].index, r["prices"]["Close"], label="Adjusted close")
    ax.set(title="Historical adjusted closing price", xlabel="Date", ylabel="Price (USD)")
    ax.legend(); ax.grid(alpha=.25); st.pyplot(fig); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r["dates"], r["actual"], label="Actual", linewidth=2)
    ax.plot(r["dates"], r["arima"], label="ARIMA forecast")
    ax.plot(r["dates"], r["lstm"], label="LSTM forecast")
    ax.set(title="Actual vs predicted prices — chronological test set", xlabel="Date", ylabel="Price (USD)")
    ax.legend(); ax.grid(alpha=.25); st.pyplot(fig); plt.close(fig)

    st.subheader("Model evaluation")
    st.dataframe(r["metrics"].round(4), use_container_width=True)
    st.caption("Lower MAE, RMSE and MAPE indicate smaller errors on this test period.")
    csv = pd.DataFrame({"Date": r["dates"], "Actual": r["actual"],
                        "ARIMA_Prediction": r["arima"], "LSTM_Prediction": r["lstm"]}).to_csv(index=False)
    st.download_button("Download test predictions (CSV)", csv, f"{r['ticker']}_predictions.csv", "text/csv")

st.divider()
st.caption("Workflow: Yahoo Finance data → chronological 80/20 split → MinMax scaling → 60-day LSTM sequences → LSTM and ARIMA forecasts → MAE, RMSE and MAPE.")
