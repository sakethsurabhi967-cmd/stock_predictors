"""Technical indicators: EMA 9/21, Bollinger Bands, volume, RSI, MACD, ATR.

All functions take/return pandas objects aligned to the input index.
Implemented directly with pandas (no TA-Lib dependency).
"""

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line


def bollinger(close: pd.Series, window: int = 20, num_std: float = 2.0):
    """Returns (middle, upper, lower, %B, bandwidth)."""
    mid = sma(close, window)
    std = close.rolling(window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    band_range = (upper - lower).replace(0, np.nan)
    pct_b = ((close - lower) / band_range).clip(-0.5, 1.5)
    bandwidth = (upper - lower) / mid
    return mid, upper, lower, pct_b, bandwidth


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def volume_features(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Volume ratio vs 20d average, z-score, and on-balance-volume slope."""
    vol = df["Volume"].astype(float)
    avg = vol.rolling(window).mean()
    std = vol.rolling(window).std().replace(0, np.nan)
    obv = (np.sign(df["Close"].diff()).fillna(0) * vol).cumsum()
    obv_slope = obv.diff(5) / (vol.rolling(window).mean() * 5)
    return pd.DataFrame(
        {
            "vol_ratio": (vol / avg).clip(0, 10),
            "vol_zscore": ((vol - avg) / std).clip(-5, 5),
            "obv_slope": obv_slope.clip(-5, 5),
        },
        index=df.index,
    )


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append every indicator column used by the model and the strategies."""
    out = df.copy()
    close = out["Close"]

    out["ema9"] = ema(close, 9)
    out["ema21"] = ema(close, 21)
    out["ema50"] = ema(close, 50)
    out["ema_gap"] = (out["ema9"] - out["ema21"]) / close        # crossover distance
    out["ema9_dist"] = (close - out["ema9"]) / close
    out["ema21_dist"] = (close - out["ema21"]) / close

    mid, upper, lower, pct_b, bandwidth = bollinger(close)
    out["bb_mid"], out["bb_upper"], out["bb_lower"] = mid, upper, lower
    out["bb_pct_b"], out["bb_bandwidth"] = pct_b, bandwidth

    out["rsi"] = rsi(close)
    macd_line, macd_sig, macd_hist = macd(close)
    out["macd_hist"] = macd_hist / close
    out["macd_cross"] = np.sign(macd_line - macd_sig)

    out["atr"] = atr(out)
    out["atr_pct"] = out["atr"] / close

    out = out.join(volume_features(out))

    out["log_ret"] = np.log(close / close.shift(1))
    out["ret_5d"] = close.pct_change(5)
    out["hl_range"] = (out["High"] - out["Low"]) / close
    out["close_pos"] = (close - out["Low"]) / (out["High"] - out["Low"]).replace(0, np.nan)

    return out
