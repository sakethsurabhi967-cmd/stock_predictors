"""Feature engineering: indicators + candlestick patterns -> scaled sequences."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from src.candlesticks import PATTERN_COLUMNS, detect_patterns
from src.indicators import add_indicators

# Scale-invariant features only (ratios/oscillators), so the model generalizes
# across price levels and time.
FEATURE_COLUMNS = [
    "log_ret", "ret_5d", "hl_range", "close_pos",
    "ema_gap", "ema9_dist", "ema21_dist",
    "bb_pct_b", "bb_bandwidth",
    "rsi", "macd_hist", "macd_cross",
    "atr_pct",
    "vol_ratio", "vol_zscore", "obv_slope",
] + PATTERN_COLUMNS


def build_feature_frame(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """OHLCV -> indicator+pattern frame with `target` (next-day log return)."""
    df = add_indicators(ohlcv)
    df = df.join(detect_patterns(ohlcv))
    df["rsi"] = df["rsi"] / 100.0  # keep oscillators in a comparable range
    df["target"] = df["log_ret"].shift(-1)
    df = df.dropna(subset=FEATURE_COLUMNS + ["target"])
    return df


def make_sequences(feat: pd.DataFrame, seq_len: int = None):
    """Sliding windows: X [n, seq_len, n_features], y_ret [n], y_dir [n]."""
    seq_len = seq_len or config.SEQ_LEN
    values = feat[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target = feat["target"].to_numpy(dtype=np.float32)

    X, y = [], []
    for i in range(seq_len, len(feat) + 1):
        X.append(values[i - seq_len:i])
        y.append(target[i - 1])
    X = np.stack(X)
    y_ret = np.array(y, dtype=np.float32)
    y_dir = (y_ret > 0).astype(np.float32)
    dates = feat.index[seq_len - 1:]
    return X, y_ret, y_dir, dates


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))
    return scaler


def apply_scaler(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    shape = X.shape
    return scaler.transform(X.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def latest_window(ohlcv: pd.DataFrame, scaler: StandardScaler, seq_len: int = None):
    """Most recent scaled window for next-day inference (no target needed)."""
    seq_len = seq_len or config.SEQ_LEN
    df = add_indicators(ohlcv).join(detect_patterns(ohlcv))
    df["rsi"] = df["rsi"] / 100.0
    df = df.dropna(subset=FEATURE_COLUMNS)
    if len(df) < seq_len:
        raise ValueError(f"Need >= {seq_len} clean rows, have {len(df)}")
    window = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)[-seq_len:]
    return apply_scaler(scaler, window[None, ...]), df
