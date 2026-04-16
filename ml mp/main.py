import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 1. STOCK LIST
# -------------------------------
stocks = ["RELIANCE.NS", "TCS.NS", "^NSEI"]

# -------------------------------
# 2. LOAD DATA (FIXED)
# -------------------------------
def load_data():
    df_list = []

    for stock in stocks:
        data = yf.download(stock, start="2020-01-01", end="2024-01-01")

        # 🔥 FIX: Flatten MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.reset_index()
        data["Stock"] = stock

        df_list.append(data)

    return pd.concat(df_list, ignore_index=True)

df = load_data()

# -------------------------------
# 3. FEATURE ENGINEERING
# -------------------------------
def add_indicators(group):
    group["MA_10"] = group["Close"].rolling(10).mean()
    group["MA_50"] = group["Close"].rolling(50).mean()
    group["EMA_10"] = group["Close"].ewm(span=10).mean()

    # RSI
    delta = group["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    group["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = group["Close"].ewm(span=12).mean()
    ema26 = group["Close"].ewm(span=26).mean()
    group["MACD"] = ema12 - ema26

    # Returns
    group["Return"] = group["Close"].pct_change()

    return group

# Apply per stock
df = df.groupby("Stock", group_keys=False).apply(add_indicators)

# -------------------------------
# 4. TARGET VARIABLE
# -------------------------------
df["Target"] = df.groupby("Stock")["Close"].shift(-1) > df["Close"]
df["Target"] = df["Target"].astype(int)

# Clean data
df.dropna(inplace=True)

# -------------------------------
# 5. FEATURES
# -------------------------------
features = ["MA_10", "MA_50", "EMA_10", "RSI", "MACD", "Volume", "Return"]

X = df[features]
y = df["Target"]

# -------------------------------
# 6. TRAIN-TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 7. MODELS
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC()
}

results = {}

# -------------------------------
# 8. TRAIN & EVALUATE
# -------------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    results[name] = acc

    print(f"\n===== {name} =====")
    print("Accuracy:", acc)
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("Classification Report:\n", classification_report(y_test, preds))

# -------------------------------
# 9. VISUALIZATIONS
# -------------------------------

# 📊 Price Trend
plt.figure()
df[df["Stock"] == "RELIANCE.NS"]["Close"].plot(title="RELIANCE Price Trend")
plt.show()

# 📊 RSI
plt.figure()
df[df["Stock"] == "RELIANCE.NS"]["RSI"].plot(title="RSI Indicator")
plt.axhline(70)
plt.axhline(30)
plt.show()

# 📊 Correlation Heatmap
plt.figure()
sns.heatmap(df[features].corr(), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()

# 📊 Feature Importance
rf = models["Random Forest"]
importances = rf.feature_importances_

pd.Series(importances, index=features).sort_values().plot(kind="barh")
plt.title("Feature Importance")
plt.show()

# 📊 Model Comparison
plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()