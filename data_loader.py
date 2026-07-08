"""OHLCV data loading for NSE/BSE stocks.

Primary source is Yahoo Finance via yfinance (free, no API key). Downloads
are cached as CSV under config.CACHE_DIR so repeated runs are fast and the
system keeps working offline once data has been fetched. A deterministic
synthetic generator is included for fully offline development/testing.
"""

import hashlib
import os
import time

import numpy as np
import pandas as pd

import config

REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]


def normalize_ticker(ticker: str) -> str:
    """Accept 'RELIANCE', 'reliance.ns', 'TCS.BO' -> Yahoo format."""
    t = ticker.strip().upper()
    if not (t.endswith(".NS") or t.endswith(".BO")):
        t += ".NS"
    return t


def _cache_path(ticker: str) -> str:
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    return os.path.join(config.CACHE_DIR, f"{ticker.replace('.', '_')}.csv")


def _read_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "Date"
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[REQUIRED_COLS].dropna()


def _download(ticker: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ConnectionError(f"yfinance returned no data for {ticker}")
    # yfinance >= 0.2 returns a column MultiIndex even for one ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[REQUIRED_COLS].dropna()
    df.index.name = "Date"
    return df


def load_ohlcv(ticker: str, period: str = None, csv: str = None,
               offline: bool = False) -> pd.DataFrame:
    """Return an OHLCV DataFrame indexed by date.

    Resolution order: explicit CSV -> fresh cache -> yfinance download
    (cached on success) -> stale cache (with a warning) -> synthetic data
    when offline=True.
    """
    ticker = normalize_ticker(ticker)
    period = period or config.HISTORY_PERIOD

    if csv:
        return _read_csv(csv)

    cache = _cache_path(ticker)
    cache_fresh = (
        os.path.exists(cache)
        and (time.time() - os.path.getmtime(cache)) < config.CACHE_MAX_AGE_HOURS * 3600
    )
    if cache_fresh:
        return _read_csv(cache)

    if not offline:
        try:
            df = _download(ticker, period)
            df.to_csv(cache)
            return df
        except Exception as exc:  # network blocked / symbol issues
            if os.path.exists(cache):
                print(f"[data] download failed ({exc}); using stale cache {cache}")
                return _read_csv(cache)
            print(f"[data] download failed ({exc}); falling back to synthetic data. "
                  f"Run with network access (or --csv) for real prices.")

    return synthetic_ohlcv(ticker)


def synthetic_ohlcv(ticker: str, days: int = 1250, start_price: float = 1500.0) -> pd.DataFrame:
    """Deterministic regime-switching random walk for offline testing.

    Seeded by ticker so each symbol gets a distinct but reproducible series.
    Not real market data - for pipeline testing only.
    """
    # stable across processes (Python's hash() is randomized per run)
    seed = int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    # regime-switching drift/vol to mimic trends, chop and shocks
    n_regimes = max(4, days // 180)
    lengths = rng.multinomial(days, np.ones(n_regimes) / n_regimes)
    drifts, vols = [], []
    for length in lengths:
        drifts.append(np.full(length, rng.normal(0.0004, 0.0012)))
        vols.append(np.full(length, rng.uniform(0.008, 0.025)))
    drift = np.concatenate(drifts)[:days]
    vol = np.concatenate(vols)[:days]

    rets = rng.normal(drift, vol)
    close = start_price * np.exp(np.cumsum(rets))

    intraday = vol * rng.uniform(0.5, 1.5, days)
    open_ = close * np.exp(rng.normal(0, vol * 0.4))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, intraday)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, intraday)))
    # volume spikes with big moves, as in real markets
    volume = (rng.lognormal(13.5, 0.35, days) * (1 + 8 * np.abs(rets))).astype(int)

    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )
    df.index.name = "Date"
    return df


def latest_price(ticker: str, offline: bool = False) -> float:
    """Most recent close - used by the paper trading engine for fills."""
    df = load_ohlcv(ticker, period="1mo", offline=offline)
    return float(df["Close"].iloc[-1])
