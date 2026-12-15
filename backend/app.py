"""
Predictive Maintenance Framework for Industrial Equipment - Backend (pure Python)

Modules
  1. Data Acquisition and Preprocessing   (pandas, NumPy)
  2. Feature Engineering                  (SciPy)
  3. Anomaly Detection & Failure Prediction (scikit-learn)
  4. Alerts

Usage
  pip install pandas numpy scipy scikit-learn joblib
  python backend.py                    # simulated data
  python backend.py my_data.csv        # CSV: timestamp,temperature,vibration,load,rpm,failure_soon
"""
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

SENSORS = ["temperature", "vibration", "load", "rpm"]
WINDOW = 30


# ---------------------------------------------------------------- Module 1
def simulate_sensor_data(n=1500, seed=42):
    """Machine runs healthy for 60% of the time, then degrades until failure."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    wear = np.clip((t - n * 0.6) / (n * 0.4), 0, 1) ** 1.5
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="min"),
        "temperature": 60 + 8 * wear + rng.normal(0, 0.8, n),
        "vibration": 0.5 + 1.8 * wear + rng.normal(0, 0.08 + 0.25 * wear, n),
        "load": 70 + 10 * np.sin(t / 60) + rng.normal(0, 2, n),
        "rpm": 1500 - 80 * wear + rng.normal(0, 8, n),
    })
    df.loc[rng.choice(n, int(n * 0.01), replace=False), "temperature"] = np.nan
    df["failure_soon"] = (wear > 0.05).astype(int)   # label: degradation has started
    return df


def load_csv(path):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    missing = [c for c in ["timestamp", *SENSORS, "failure_soon"] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return df.sort_values("timestamp").reset_index(drop=True)


def preprocess(df):
    """Fill missing sensor values by interpolation."""
    df = df.copy()
    df[SENSORS] = df[SENSORS].interpolate(limit_direction="both")
    return df


# ---------------------------------------------------------------- Module 2
def _dominant_freq(x):
    spec = np.abs(rfft(x - x.mean()))
    return rfftfreq(len(x), d=1.0)[np.argmax(spec[1:]) + 1]


def build_features(df, window=WINDOW):
    """Rolling statistics + RMS, kurtosis and FFT peak of vibration."""
    out = pd.DataFrame({"timestamp": df["timestamp"]})
    for c in SENSORS:
        r = df[c].rolling(window)
        out[f"{c}_mean"], out[f"{c}_std"] = r.mean(), r.std()
    v = df["vibration"].rolling(window)
    out["vib_rms"] = v.apply(lambda x: np.sqrt(np.mean(x ** 2)), raw=True)
    out["vib_kurtosis"] = v.apply(kurtosis, raw=True)
    out["vib_fft_peak"] = v.apply(_dominant_freq, raw=True)
    if "failure_soon" in df.columns:
        out["failure_soon"] = df["failure_soon"].values
    return out.dropna().reset_index(drop=True)


# ---------------------------------------------------------------- Module 3
class PredictiveMaintenanceModel:
    def __init__(self, contamination=0.05, n_estimators=150):
        self.scaler = StandardScaler()
        self.iso = IsolationForest(n_estimators=n_estimators,
                                   contamination=contamination, random_state=0)
        self.rf = RandomForestClassifier(n_estimators=n_estimators, random_state=0)
        self.cols = []

    def fit(self, feats, train_frac=0.8, healthy_frac=0.4):
        """Time-based split: train on the earlier data, test on the later data
        (random splits leak information between overlapping rolling windows)."""
        self.cols = [c for c in feats.columns if c not in ("timestamp", "failure_soon")]
        cut = int(len(feats) * train_frac)
        train, test = feats.iloc[:cut], feats.iloc[cut:]

        Xtr = self.scaler.fit_transform(train[self.cols])
        self.iso.fit(Xtr[: int(len(Xtr) * healthy_frac)])      # learn "normal" only
        self.rf.fit(Xtr, train["failure_soon"])

        Xte = self.scaler.transform(test[self.cols])
        rep = classification_report(test["failure_soon"], self.rf.predict(Xte),
                                    output_dict=True, zero_division=0)
        return rep

    def predict(self, feats):
        X = self.scaler.transform(feats[self.cols])
        out = feats[["timestamp"]].copy()
        out["anomaly"] = (self.iso.predict(X) == -1).astype(int)
        out["anomaly_score"] = -self.iso.score_samples(X)
        proba = self.rf.predict_proba(X)
        out["failure_risk"] = proba[:, list(self.rf.classes_).index(1)] if 1 in self.rf.classes_ else 0.0
        out["health"] = 100 * (1 - out["failure_risk"])
        return out

    def save(self, path="pm_model.joblib"):
        joblib.dump(self, path)

    @staticmethod
    def load(path="pm_model.joblib"):
        return joblib.load(path)


# ---------------------------------------------------------------- Module 4
def generate_alerts(pred, threshold=0.7):
    """CRITICAL: failure risk >= threshold. WARNING: anomaly only."""
    rows = pred[(pred["failure_risk"] >= threshold) | (pred["anomaly"] == 1)]
    return pd.DataFrame({
        "timestamp": rows["timestamp"],
        "level": np.where(rows["failure_risk"] >= threshold, "CRITICAL", "WARNING"),
        "failure_risk": rows["failure_risk"].round(3),
        "health": rows["health"].round(1),
    })


def current_status(pred, threshold=0.7):
    last = pred.iloc[-1]
    if last["failure_risk"] >= threshold:
        return "CRITICAL - schedule maintenance now"
    return "WARNING - unusual behaviour" if last["anomaly"] else "NORMAL"


# ---------------------------------------------------------------- Main
def main():
    raw = load_csv(sys.argv[1]) if len(sys.argv) > 1 else simulate_sensor_data()
    feats = build_features(preprocess(raw))

    model = PredictiveMaintenanceModel()
    rep = model.fit(feats)
    model.save()
    print("Hold-out (later 20% of time) results")
    print(f"  accuracy        : {rep['accuracy']:.3f}")
    if "1" in rep:
        print(f"  failure precision/recall/F1: "
              f"{rep['1']['precision']:.3f} / {rep['1']['recall']:.3f} / {rep['1']['f1-score']:.3f}")

    pred = model.predict(feats)
    alerts = generate_alerts(pred)
    print(f"\nCurrent status : {current_status(pred)}")
    print(f"Health score   : {pred['health'].iloc[-1]:.0f}/100")
    print(f"Alerts raised  : {len(alerts)}")
    print(alerts.head(5).to_string(index=False))
    alerts.to_csv("alerts.csv", index=False)
    pred.to_csv("predictions.csv", index=False)
    print("\nSaved: pm_model.joblib, predictions.csv, alerts.csv")


if __name__ == "__main__":
    main()