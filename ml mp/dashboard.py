import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np

st.title("📈 Stock Market Trend Dashboard")

stock = st.selectbox("Select Stock", ["RELIANCE.NS", "TCS.NS", "^NSEI"])

data = yf.download(stock, start="2022-01-01")

# Fix MultiIndex if exists
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

st.subheader("Raw Data")
st.dataframe(data.tail(10))

st.subheader("Price Chart")
st.line_chart(data["Close"])

# RSI
delta = data["Close"].diff()
gain = delta.where(delta > 0, 0).rolling(14).mean()
loss = -delta.where(delta < 0, 0).rolling(14).mean()
rs = gain / loss
data["RSI"] = 100 - (100 / (1 + rs))

st.subheader("RSI Indicator")
st.line_chart(data["RSI"])

# Moving Average
data["MA_10"] = data["Close"].rolling(10).mean()

st.subheader("Moving Average")
st.line_chart(data[["Close", "MA_10"]])

# Prediction
data["Target"] = np.where(data["Close"].shift(-1) > data["Close"], "Rise", "Fall")

st.subheader("Latest Prediction")
st.write(data["Target"].iloc[-2])