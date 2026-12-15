"""
Predictive Maintenance Framework for Industrial Equipment - Dashboard (frontend)

Modules shown in the UI:
  1. Data Acquisition and Preprocessing  (pandas, NumPy)
  2. Feature Engineering                 (SciPy: RMS, kurtosis, FFT, rolling stats)
  3. Anomaly Detection and Failure Prediction (scikit-learn: Isolation Forest, Random Forest)
  4. Alerts and Visualization            (Matplotlib, Streamlit)

Run:
    pip install streamlit pandas numpy scipy scikit-learn matplotlib
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import kurtosis
from scipy.fft import rfft, rfftfreq
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

st.set_page_config(page_title="Predictive Maintenance", page_icon="🛠️", layout="wide")

# ----------------------------------------------------------------------------
# Module 1: Data acquisition and preprocessing
# ----------------------------------------------------------------------------
def simulate_sensor_data(n=1500, fs=100, seed=42):
    """Simulate a machine that slowly degrades and fails near the end."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    wear = np.clip((t - n * 0.6) / (n * 0.4), 0, 1) ** 1.5  # 0 -> 1 over last 40%

    temperature = 60 + 8 * wear + rng.normal(0, 0.8, n)
    vibration = 0.5 + 1.8 * wear + rng.normal(0, 0.08 + 0.25 * wear, n)
    load = 70 + 10 * np.sin(t / 60) + rng.normal(0, 2, n)
    rpm = 1500 - 80 * wear + rng.normal(0, 8, n)

    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
            "temperature": temperature,
            "vibration": vibration,
            "load": load,
            "rpm": rpm,
        }
    )
    # Inject missing values to show the cleaning step
    idx = rng.choice(n, size=int(n * 0.01), replace=False)
    df.loc[idx, "temperature"] = np.nan
    # Failure label: failure within the next 150 steps of wear > 0.35
    df["failure_soon"] = (wear > 0.35).astype(int)
    return df


def preprocess(df, resample_rule):
    df = df.copy().set_index("timestamp")
    df = df.interpolate(limit_direction="both")
    if resample_rule != "None":
        df = df.resample(resample_rule).mean()
        df["failure_soon"] = (df["failure_soon"] > 0.5).astype(int)
    return df.reset_index()


# ----------------------------------------------------------------------------
# Module 2: Feature engineering
# ----------------------------------------------------------------------------
def build_features(df, window):
    f = pd.DataFrame({"timestamp": df["timestamp"]})
    for col in ["temperature", "vibration", "load", "rpm"]:
        r = df[col].rolling(window, min_periods=window)
        f[f"{col}_mean"] = r.mean()
        f[f"{col}_std"] = r.std()
    vib = df["vibration"]
    f["vib_rms"] = vib.rolling(window).apply(lambda x: np.sqrt(np.mean(x**2)), raw=True)
    f["vib_kurtosis"] = vib.rolling(window).apply(lambda x: kurtosis(x), raw=True)

    def dominant_freq(x):
        x = x - np.mean(x)
        spec = np.abs(rfft(x))
        freqs = rfftfreq(len(x), d=1.0)
        return freqs[np.argmax(spec[1:]) + 1]

    f["vib_fft_peak"] = vib.rolling(window).apply(dominant_freq, raw=True)
    f["failure_soon"] = df["failure_soon"].values
    return f.dropna().reset_index(drop=True)


# ----------------------------------------------------------------------------
# Module 3: Anomaly detection and failure prediction
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_models(features, contamination, n_estimators):
    X = features.drop(columns=["timestamp", "failure_soon"])
    y = features["failure_soon"]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # Isolation Forest is trained on the early "healthy" portion only
    healthy = Xs[: int(len(Xs) * 0.4)]
    iso = IsolationForest(
        n_estimators=n_estimators, contamination=contamination, random_state=0
    ).fit(healthy)

    Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.25, random_state=0, stratify=y)
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=0).fit(Xtr, ytr)
    report = classification_report(yte, rf.predict(Xte), output_dict=True, zero_division=0)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    return scaler, iso, rf, report, importances


# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
st.sidebar.title("🛠️ Controls")
source = st.sidebar.radio("Data source", ["Simulated machine", "Upload CSV"])
resample_rule = st.sidebar.selectbox("Resample", ["None", "2min", "5min"])
window = st.sidebar.slider("Rolling window (samples)", 10, 100, 30, step=5)
contamination = st.sidebar.slider("Anomaly sensitivity (contamination)", 0.01, 0.20, 0.05, 0.01)
n_estimators = st.sidebar.slider("Trees in forests", 50, 300, 150, step=50)
alert_threshold = st.sidebar.slider("Failure-risk alert threshold", 0.3, 0.95, 0.7, 0.05)

if source == "Upload CSV":
    st.sidebar.caption(
        "CSV columns: timestamp, temperature, vibration, load, rpm, failure_soon (0/1)"
    )
    up = st.sidebar.file_uploader("Sensor CSV", type="csv")
    if up is None:
        st.info("Upload a CSV or switch to the simulated machine.")
        st.stop()
    raw = pd.read_csv(up, parse_dates=["timestamp"])
else:
    raw = simulate_sensor_data()

# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
clean = preprocess(raw, resample_rule)
feats = build_features(clean, window)
scaler, iso, rf, report, importances = train_models(feats, contamination, n_estimators)

X = scaler.transform(feats.drop(columns=["timestamp", "failure_soon"]))
feats["anomaly"] = (iso.predict(X) == -1).astype(int)
feats["anomaly_score"] = -iso.score_samples(X)
feats["failure_risk"] = rf.predict_proba(X)[:, 1]
# Health score: 100 = healthy, 0 = about to fail
feats["health"] = 100 * (1 - feats["failure_risk"])

latest = feats.iloc[-1]
timeline = st.sidebar.slider("Replay up to sample", 50, len(feats), len(feats))
view = feats.iloc[:timeline]
now = view.iloc[-1]

# ----------------------------------------------------------------------------
# Module 4: Alerts and visualization
# ----------------------------------------------------------------------------
st.title("Predictive Maintenance Framework for Industrial Equipment")
st.caption("Sensor data → features → anomaly detection & failure estimation → alerts")

if now["failure_risk"] >= alert_threshold:
    st.error(f"🔴 MAINTENANCE ALERT: failure risk {now['failure_risk']:.0%}. Schedule inspection now.")
elif now["anomaly"] == 1:
    st.warning("🟠 Unusual behaviour detected. Monitor closely.")
else:
    st.success("🟢 Equipment operating normally.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Health score", f"{now['health']:.0f} / 100")
c2.metric("Failure risk", f"{now['failure_risk']:.0%}")
c3.metric("Anomalies so far", int(view["anomaly"].sum()))
c4.metric("Latest vibration RMS", f"{now['vib_rms']:.2f}")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Live trends", "🧮 Features", "🤖 Models", "🔔 Alert log"])

with tab1:
    sensors = clean.iloc[window - 1 : window - 1 + len(feats)].iloc[:timeline]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(sensors["timestamp"], sensors["temperature"], color="tab:red")
    axes[0].set_ylabel("Temp (°C)")
    axes[1].plot(sensors["timestamp"], sensors["vibration"], color="tab:blue")
    an = view[view["anomaly"] == 1]
    axes[1].scatter(
        an["timestamp"],
        sensors.set_index("timestamp").reindex(an["timestamp"])["vibration"],
        color="orange", s=10, label="Anomaly", zorder=3,
    )
    axes[1].set_ylabel("Vibration (g)")
    axes[1].legend(loc="upper left")
    axes[2].plot(view["timestamp"], view["health"], color="tab:green")
    axes[2].axhline(100 * (1 - alert_threshold), color="red", ls="--", label="Alert level")
    axes[2].set_ylabel("Health score")
    axes[2].legend(loc="lower left")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

with tab2:
    st.write("Engineered features (latest rows)")
    st.dataframe(view.tail(50).round({c:3 for c in view.select_dtypes("number").columns}), width='stretch')
    fig2, ax = plt.subplots(figsize=(9, 3))
    ax.plot(view["timestamp"], view["vib_kurtosis"], label="Kurtosis")
    ax.plot(view["timestamp"], view["vib_rms"], label="RMS")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig2)

with tab3:
    m1, m2 = st.columns(2)
    with m1:
        st.subheader("Random Forest: failure estimation")
        st.metric("Accuracy (hold-out)", f"{report['accuracy']:.1%}")
        st.metric("Recall, failure class", f"{report['1']['recall']:.1%}")
        fig3, ax = plt.subplots(figsize=(5, 4))
        importances.plot.barh(ax=ax, color="tab:purple")
        ax.set_title("Feature importance")
        fig3.tight_layout()
        st.pyplot(fig3)
    with m2:
        st.subheader("Isolation Forest: anomaly score")
        fig4, ax = plt.subplots(figsize=(5, 4))
        ax.hist(view["anomaly_score"], bins=40, color="tab:orange")
        ax.set_xlabel("Anomaly score (higher = more unusual)")
        fig4.tight_layout()
        st.pyplot(fig4)

with tab4:
    alerts = view[(view["failure_risk"] >= alert_threshold) | (view["anomaly"] == 1)].copy()
    alerts["level"] = np.where(alerts["failure_risk"] >= alert_threshold, "CRITICAL", "WARNING")
    st.write(f"{len(alerts)} alert events")
    st.dataframe(
        alerts[["timestamp", "level", "failure_risk", "anomaly_score", "health"]]
        .tail(100)
        .round(3),
        width='stretch',
    )
    st.download_button("Download alert log (CSV)", alerts.to_csv(index=False), "alerts.csv")