"""Stock price prediction with LSTM - Jathin M (4PS24CI023)
Run: pip install tensorflow pandas numpy scikit-learn matplotlib ; python stock_lstm.py
Keep NSE-TATAGLOBAL.csv in the same folder."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler

SEED, WINDOW = 42, 60
tf.keras.utils.set_random_seed(SEED)

# 1. Load and clean
df = pd.read_csv("NSE-TATAGLOBAL.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
df = df.rename(columns={"Total Trade Quantity": "Volume"})[["Date", "Open", "Close", "Volume"]].dropna()
o, c, v = df.Open.values, df.Close.values, np.log(df.Volume.values)

# 2. Sliding windows. Each window is expressed relative to its last day,
#    so the model still works when prices move outside the training range.
X, y, idx = [], [], []
for t in range(WINDOW, len(df) + 1):          # window = days t-WINDOW .. t-1
    s, last = slice(t - WINDOW, t), c[t - 1]
    X.append(np.stack([o[s] / last - 1, c[s] / last - 1, v[s] - v[s].mean()], axis=1))
    if t < len(df):
        y.append(c[t] / last - 1); idx.append(t)   # target: next-day return
X, y, idx = np.array(X), np.array(y), np.array(idx)
X_future, X = X[-1:], X[:-1]

# 3. Chronological split 70/15/15; scalers fitted on training data only
n = len(y); a, b = int(.70 * n), int(.85 * n)
xs = StandardScaler().fit(X[:a].reshape(-1, 3))
scale = lambda z: xs.transform(z.reshape(-1, 3)).reshape(z.shape)
Xs, Xf = scale(X), scale(X_future)
y_std = y[:a].std()
ys = y / y_std

# 4. Model
model = models.Sequential([
    layers.Input((WINDOW, 3)),
    layers.LSTM(50, return_sequences=True), layers.Dropout(0.2),
    layers.LSTM(50), layers.Dropout(0.2),
    layers.Dense(25, activation="relu"), layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
model.summary()
stop = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
hist = model.fit(Xs[:a], ys[:a], validation_data=(Xs[a:b], ys[a:b]),
                 epochs=60, batch_size=32, callbacks=[stop], verbose=2)

# 5. Evaluate on the unseen test period, in rupees
pred = c[idx[b:] - 1] * (1 + model.predict(Xs[b:], verbose=0).ravel() * y_std)
actual, naive, dates = c[idx[b:]], c[idx[b:] - 1], df.Date.values[idx[b:]]
def metrics(p):
    e = actual - p
    return np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), np.mean(np.abs(e / actual)) * 100
for name, p in [("LSTM", pred), ("Naive baseline", naive)]:
    print("%s: RMSE=%.3f MAE=%.3f MAPE=%.3f%%" % (name, *metrics(p)))
moved = actual != naive
print("Direction accuracy: %.1f%%" % (100 * np.mean(np.sign(pred - naive)[moved] == np.sign(actual - naive)[moved])))
print("Rows", len(df), "Range", df.Date.min().date(), df.Date.max().date())
print("Samples train/val/test", a, b - a, n - b, "Test from", str(dates[0])[:10])
print("Epochs run", len(hist.history["loss"]), "Params", model.count_params())

# 6. Next trading day forecast
nxt = c[-1] * (1 + model.predict(Xf, verbose=0)[0, 0] * y_std)
print("Last close %.2f, next-day forecast %.2f" % (c[-1], nxt))

# 7. Plots
def save(name, title, ylabel):
    plt.title(title); plt.ylabel(ylabel); plt.legend(); plt.tight_layout()
    plt.savefig(name, dpi=130); plt.close()
plt.figure(figsize=(9, 4)); plt.plot(df.Date, df.Close, label="Close")
save("history.png", "Tata Global Beverages closing price", "INR")
plt.figure(figsize=(9, 4)); plt.plot(dates, actual, label="Actual"); plt.plot(dates, pred, label="LSTM prediction")
save("prediction.png", "Test period: actual vs predicted close", "INR")
plt.figure(figsize=(9, 4)); plt.plot(hist.history["loss"], label="Train"); plt.plot(hist.history["val_loss"], label="Validation")
save("loss.png", "Training and validation loss", "MSE (scaled)")
model.save("stock_lstm_model.keras")
