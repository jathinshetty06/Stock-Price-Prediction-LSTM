import numpy as np, pandas as pd, streamlit as st, tensorflow as tf
import plotly.graph_objects as go

WINDOW = 60
st.set_page_config(page_title="Stock Price Prediction (LSTM)", page_icon="📈", layout="wide")

def clean(df):
    df = df.rename(columns={"Total Trade Quantity": "Volume"})
    df = df[["Date", "Open", "Close", "Volume"]].dropna()
    df["Date"] = pd.to_datetime(df["Date"])
    return df[df.Volume > 0].sort_values("Date").reset_index(drop=True)

def windows(df):
    o, c, v = df.Open.values, df.Close.values, np.log(df.Volume.values)
    X = []
    for t in range(WINDOW, len(df) + 1):
        s, last = slice(t - WINDOW, t), c[t - 1]
        X.append(np.stack([o[s] / last - 1, c[s] / last - 1, v[s] - v[s].mean()], axis=1))
    return np.array(X)

@st.cache_resource
def load():
    """Load the model and rebuild the scaling values from the training data (first 70%)."""
    model = tf.keras.models.load_model("stock_lstm_model.keras")
    df = clean(pd.read_csv("NSE-TATAGLOBAL.csv"))
    X, c = windows(df)[:-1], df.Close.values
    y = c[WINDOW:] / c[WINDOW - 1:-1] - 1
    a = int(.70 * len(y))
    flat = X[:a].reshape(-1, 3)
    return model, df, flat.mean(0), flat.std(0), y[:a].std()

st.markdown("""<style>
.stApp{background-image:radial-gradient(circle at 0% 0%,rgba(124,58,237,.22),transparent 45%),
 radial-gradient(circle at 100% 15%,rgba(6,182,212,.22),transparent 45%),
 radial-gradient(circle at 50% 100%,rgba(236,72,153,.16),transparent 50%)}
.block-container{max-width:1150px;padding-top:3.5rem}
.banner{background:linear-gradient(120deg,#4f46e5,#9333ea,#db2777,#f97316);background-size:300% 300%;
 animation:flow 10s ease infinite;border-radius:20px;padding:30px 34px;margin-bottom:22px;
 box-shadow:0 12px 30px rgba(147,51,234,.35)}
.banner h2{color:#fff;margin:0;padding:0}.banner p{color:#fff;margin:6px 0 0}
@keyframes flow{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:8px 0 16px}
.card{border-radius:16px;padding:16px 18px;color:#fff;box-shadow:0 8px 20px rgba(0,0,0,.18);
 transition:transform .25s,box-shadow .25s;animation:rise .6s ease both}
.card:hover{transform:translateY(-6px);box-shadow:0 16px 30px rgba(0,0,0,.28)}
.card small{display:block;font-size:.85rem}.card b{display:block;font-size:1.6rem;margin:4px 0}
@keyframes rise{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
.blue{background:linear-gradient(135deg,#1d4ed8,#0e7490)}.violet{background:linear-gradient(135deg,#6d28d9,#a21caf)}
.green{background:linear-gradient(135deg,#047857,#15803d)}.red{background:linear-gradient(135deg,#b91c1c,#be185d)}
.orange{background:linear-gradient(135deg,#c2410c,#b45309)}
[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#7c3aed,#db2777);border:0;color:#fff;
 border-radius:30px;padding:.5rem 1.6rem;transition:transform .2s,box-shadow .2s}
[data-testid="stBaseButton-primary"]:hover{transform:scale(1.05);box-shadow:0 6px 20px rgba(219,39,119,.5)}
</style><div class="banner"><h2>📈 Stock Price Trend Forecaster</h2>
<p>LSTM deep learning · Jathin M · 4PS24CI023 · Academic project, not financial advice</p></div>""",
unsafe_allow_html=True)

model, default_df, mean, std, y_std = load()
file = st.file_uploader("Upload a CSV (Date, Open, Close, Volume) or use the sample data", type="csv")
try:
    df = clean(pd.read_csv(file)) if file else default_df
except (KeyError, ValueError):
    st.error("The CSV needs Date, Open, Close and Volume columns.")
    st.stop()
if len(df) <= WINDOW + 1:
    st.error("At least 62 rows of data are needed.")
    st.stop()

pred_ret = model.predict((windows(df) - mean) / std, verbose=0).ravel() * y_std
c = df.Close.values
pred = c[WINDOW - 1:] * (1 + pred_ret)          # pred[:-1] lines up with known days

def cards(items):
    html = "".join(f'<div class="card {color}"><small>{title}</small><b>{value}</b><small>{note}</small></div>'
                   for color, title, value, note in items)
    st.markdown(f'<div class="cards">{html}</div>', unsafe_allow_html=True)

def show(fig, height=430):
    fig.update_layout(height=height, hovermode="x unified", yaxis_title="Price (₹)",
                      margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig)

days = min(297, len(df) - WINDOW)
actual, p, naive = c[-days:], pred[:-1][-days:], c[-days - 1:-1]
dates = df.Date[-days:]
move = np.diff(p, prepend=p[0])                 # day-to-day change in predicted price
total = p[-1] - p[0]
hi, lo = p.argmax(), p.argmin()

cards([
    ("blue", "Latest predicted price", f"₹{p[-1]:.2f}", f"{dates.iloc[-1]:%d %b %Y}"),
    ("green" if move[-1] >= 0 else "red", "Change from previous day",
     f"{'▲' if move[-1] >= 0 else '▼'} ₹{abs(move[-1]):.2f}", f"{move[-1] / p[-2 if days > 1 else -1] * 100:+.2f}%"),
    ("green" if total >= 0 else "red", f"Change over {days} days",
     f"{'▲' if total >= 0 else '▼'} ₹{abs(total):.2f}", f"{total / p[0] * 100:+.2f}%"),
    ("violet", "Highest predicted", f"₹{p[hi]:.2f}", f"{dates.iloc[hi]:%d %b %Y}"),
    ("orange", "Lowest predicted", f"₹{p[lo]:.2f}", f"{dates.iloc[lo]:%d %b %Y}"),
    ("green", "Days price went up", f"▲ {(move > 0).sum()}", f"Biggest rise ₹{max(move.max(), 0):.2f}"),
    ("red", "Days price went down", f"▼ {(move < 0).sum()}", f"Biggest fall ₹{abs(min(move.min(), 0)):.2f}"),
])

test, changes, data = st.tabs(["📊 Price trend", "🔺 Daily changes", "🗂️ Data"])
with test:
    def toggle_actual():
        st.session_state.show_actual = not st.session_state.get("show_actual", False)
    shown = st.session_state.get("show_actual", False)
    st.button("Hide actual trend" if shown else "Show actual trend", type="primary",
              icon=":material/visibility_off:" if shown else ":material/show_chart:",
              on_click=toggle_actual)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=p, name="Predicted", line=dict(color="#f97316", width=3),
                             fill="tozeroy", fillcolor="rgba(249,115,22,.15)"))
    if shown:
        fig.add_trace(go.Scatter(x=dates, y=actual, name="Actual", line=dict(color="#06b6d4", width=2.5)))
    fig.add_trace(go.Scatter(x=[dates.iloc[hi], dates.iloc[lo]], y=[p[hi], p[lo]], name="High / Low",
                             mode="markers", marker=dict(size=13, color=["#16a34a", "#dc2626"],
                                                         symbol=["triangle-up", "triangle-down"])))
    low = min(p.min(), actual.min() if shown else p.min())
    top = max(p.max(), actual.max() if shown else p.max())
    fig.update_yaxes(range=[low * .95, top * 1.05])
    fig.update_xaxes(rangeselector=dict(buttons=[
        dict(count=1, label="1M", step="month", stepmode="backward"),
        dict(count=3, label="3M", step="month", stepmode="backward"),
        dict(count=6, label="6M", step="month", stepmode="backward"),
        dict(step="all", label="All")], bgcolor="#7c3aed", activecolor="#db2777",
        font=dict(color="#fff"), y=1.02, x=1, xanchor="right"))
    show(fig)
    if shown:
        hit = np.mean(np.sign(p - naive) == np.sign(actual - naive)) * 100
        cards([("blue", "Latest actual price", f"₹{actual[-1]:.2f}", f"Gap ₹{abs(actual[-1] - p[-1]):.2f}"),
               ("violet", "Up/down direction correct", f"{hit:.1f}%", "Days the model called the move right")])
        def scores(x):
            e = actual - x
            return [np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), np.mean(np.abs(e / actual)) * 100]
        st.table(pd.DataFrame([scores(p), scores(naive)], index=["LSTM", "Naive baseline"],
                              columns=["RMSE", "MAE", "MAPE (%)"]).round(3))
with changes:
    bars = go.Figure(go.Bar(x=dates, y=move, name="Change",
                            marker_color=np.where(move >= 0, "#16a34a", "#dc2626")))
    show(bars, 320)
    table = pd.DataFrame({"Date": dates.dt.date, "Predicted (₹)": p, "Change (₹)": move,
                          "Trend": np.select([move > 0, move < 0], ["▲ Increase", "▼ Decrease"], "No change")})
    st.dataframe(table.iloc[::-1].style
                 .map(lambda v: "color:#16a34a" if v.startswith("▲") else "color:#dc2626" if v.startswith("▼") else "",
                      subset=["Trend"])
                 .format({"Predicted (₹)": "{:.2f}", "Change (₹)": "{:+.2f}"}), hide_index=True)
with data:
    st.dataframe(df.tail(100), hide_index=True)
