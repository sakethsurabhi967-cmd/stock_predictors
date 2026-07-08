"""Candlestick pattern detection implemented in pure pandas/numpy.

Each detector returns an integer Series aligned to the input index:
+1 = bullish occurrence, -1 = bearish occurrence, 0 = absent. These become
model features and confirmation votes in the trading strategies.
"""

import numpy as np
import pandas as pd

PATTERN_COLUMNS = [
    "cdl_doji", "cdl_hammer", "cdl_shooting_star", "cdl_engulfing",
    "cdl_harami", "cdl_piercing_darkcloud", "cdl_star", "cdl_three_soldiers_crows",
    "cdl_marubozu",
]


def _parts(df):
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    avg_body = body.rolling(14).mean()
    return o, h, l, c, body, rng, upper, lower, avg_body


def detect_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, body, rng, upper, lower, avg_body = _parts(df)
    bull = c > o
    bear = o > c
    prev_bull, prev_bear = bull.shift(1, fill_value=False), bear.shift(1, fill_value=False)
    o1, c1, body1 = o.shift(1), c.shift(1), body.shift(1)
    # short-term context: was price falling/rising into this candle?
    downtrend = c.shift(1) < c.shift(1).rolling(5).mean()
    uptrend = c.shift(1) > c.shift(1).rolling(5).mean()

    out = pd.DataFrame(0, index=df.index, columns=PATTERN_COLUMNS, dtype=np.int8)

    # Doji: tiny body inside a meaningful range (indecision)
    doji = (body <= 0.1 * rng) & (rng > 0.5 * avg_body.replace(0, np.nan))
    out["cdl_doji"] = doji.fillna(False).astype(np.int8)

    # Hammer (bullish, after decline): long lower shadow, small upper
    hammer = (lower >= 2 * body) & (upper <= 0.3 * body.replace(0, np.nan)) & downtrend
    out["cdl_hammer"] = np.where(hammer.fillna(False), 1, 0)

    # Shooting star (bearish, after rise): long upper shadow, small lower
    star = (upper >= 2 * body) & (lower <= 0.3 * body.replace(0, np.nan)) & uptrend
    out["cdl_shooting_star"] = np.where(star.fillna(False), -1, 0)

    # Engulfing: current body fully engulfs previous, opposite colors
    bull_eng = bull & prev_bear & (c >= o1) & (o <= c1) & (body > body1)
    bear_eng = bear & prev_bull & (o >= c1) & (c <= o1) & (body > body1)
    out["cdl_engulfing"] = np.where(bull_eng, 1, np.where(bear_eng, -1, 0))

    # Harami: small body inside previous large body
    inside = (pd.concat([o, c], axis=1).max(axis=1) <= pd.concat([o1, c1], axis=1).max(axis=1)) & \
             (pd.concat([o, c], axis=1).min(axis=1) >= pd.concat([o1, c1], axis=1).min(axis=1))
    small_in_big = inside & (body < 0.6 * body1)
    out["cdl_harami"] = np.where(small_in_big & prev_bear, 1,
                                 np.where(small_in_big & prev_bull, -1, 0))

    # Piercing line / dark cloud cover
    mid1 = (o1 + c1) / 2
    piercing = prev_bear & bull & (o < c1) & (c > mid1) & (c < o1) & downtrend
    darkcloud = prev_bull & bear & (o > c1) & (c < mid1) & (c > o1) & uptrend
    out["cdl_piercing_darkcloud"] = np.where(piercing.fillna(False), 1,
                                             np.where(darkcloud.fillna(False), -1, 0))

    # Morning / evening star (3-candle reversal)
    big_bear1 = bear.shift(2, fill_value=False) & (body.shift(2) > avg_body.shift(2))
    small_mid = body.shift(1) < 0.5 * avg_body.shift(1)
    morning = big_bear1 & small_mid & bull & (c > (o.shift(2) + c.shift(2)) / 2)
    big_bull1 = bull.shift(2, fill_value=False) & (body.shift(2) > avg_body.shift(2))
    evening = big_bull1 & small_mid & bear & (c < (o.shift(2) + c.shift(2)) / 2)
    out["cdl_star"] = np.where(morning.fillna(False), 1,
                               np.where(evening.fillna(False), -1, 0))

    # Three white soldiers / three black crows
    strong = body > 0.8 * avg_body
    soldiers = bull & bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False) & \
        (c > c.shift(1)) & (c.shift(1) > c.shift(2)) & strong
    crows = bear & bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False) & \
        (c < c.shift(1)) & (c.shift(1) < c.shift(2)) & strong
    out["cdl_three_soldiers_crows"] = np.where(soldiers.fillna(False), 1,
                                               np.where(crows.fillna(False), -1, 0))

    # Marubozu: full-range body, strong conviction candle
    maru = body >= 0.9 * rng
    out["cdl_marubozu"] = np.where((maru & bull).fillna(False), 1,
                                   np.where((maru & bear).fillna(False), -1, 0))

    return out


def pattern_score(df: pd.DataFrame) -> pd.Series:
    """Net bullish-minus-bearish pattern vote per bar (excludes neutral doji)."""
    pats = detect_patterns(df)
    return pats.drop(columns=["cdl_doji"]).sum(axis=1).astype(float)
