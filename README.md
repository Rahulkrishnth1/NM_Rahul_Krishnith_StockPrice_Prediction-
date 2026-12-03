# Stock Price Prediction using LSTM and ARIMA

A Python time-series forecasting project comparing an LSTM neural network with an ARIMA statistical baseline using historical stock-market data.

## Features
- Downloads adjusted closing prices using Yahoo Finance (`yfinance`).
- Uses a chronological 80/20 train/test split.
- Fits `MinMaxScaler` on training data only.
- Creates rolling look-back sequences (default: 60 trading days).
- Trains an LSTM model using TensorFlow/Keras.
- Fits ARIMA(5,1,0) on the training data.
- Compares predictions using MAE, RMSE and MAPE.
- Displays charts in Streamlit and exports test predictions to CSV.

## Stack
Python, TensorFlow, Keras, Pandas, NumPy, yfinance, Statsmodels, Scikit-learn, Matplotlib and Streamlit.

## Windows setup
Use Python 3.10–3.12 for best TensorFlow compatibility.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown in the terminal. The default ticker is AAPL. Choose a data period and click **Run forecasting experiment**.

## Methodology
1. Retrieve historical adjusted closing prices.
2. Split chronologically: first 80% for training, final 20% for testing.
3. Fit MinMaxScaler on training prices only.
4. Create 60-day sequences to predict the next trading-day price.
5. Train an LSTM network on training sequences.
6. Fit ARIMA(5,1,0) on training prices and forecast the test horizon.
7. Evaluate both models on the held-out test period using MAE, RMSE and MAPE.

## Limitations
Historical prices do not capture all factors affecting markets. Forecast accuracy varies by ticker and time period. ARIMA forecasts here are generated from the training period and are not updated using each new test observation. This is an educational experiment, not a trading system or investment advice.

## Provenance and submission note
This is a clean, reproducible implementation based on the project description and methods in the supplied resume (LSTM/ARIMA, feature scaling and time-aware preprocessing). It is not claimed to be the original historical source code. Run it, understand it, and confirm it matches the work you actually completed before submitting it as your own. Update settings if your original implementation differed.
