"""Trading strategies producing a signal series: +1 long, 0 flat, -1 exit/avoid.

All strategies are long-only (Indian delivery trading; shorting needs F&O).
`combined` fuses the AI model with the technical strategies and is the
default for backtesting and auto paper trading.
"""

import numpy as np
import pandas as pd
import torch

import config
from src.candlesticks import pattern_score
from src.features import apply_scaler, build_feature_frame, make_sequences

STRATEGIES = ["ema_crossover", "bollinger", "ai", "combined"]


def rsi_momentum_band(feat: pd.DataFrame) -> pd.Series:
    """True where RSI sits in the momentum buy zone (45-70 by default).

    Below 45 the trend lacks strength; above 70 the stock is overbought.
    Gates momentum entries (EMA crossover, combined, AI-driven buys) —
    intentionally NOT the Bollinger mean-reversion leg, which buys oversold.
    """
    rsi = feat["rsi"] * 100  # feature frame stores RSI scaled to 0-1
    return (rsi >= config.RSI_BUY_MIN) & (rsi <= config.RSI_BUY_MAX)


def ema_crossover_signal(feat: pd.DataFrame) -> pd.Series:
    """EMA 9/21 golden-cross trend following, volume + candlestick confirmed.

    Enter when EMA9 crosses above EMA21 on above-average volume (or with a
    bullish candle pattern); stay long while the fast EMA holds above the
    slow one; exit on the cross back down.
    """
    cross_up = (feat["ema_gap"] > 0) & (feat["ema_gap"].shift(1) <= 0)
    cross_down = (feat["ema_gap"] < 0) & (feat["ema_gap"].shift(1) >= 0)
    confirmed = feat["vol_ratio"] > 1.1
    patterns = pattern_score(feat)
    rsi_ok = rsi_momentum_band(feat)

    sig = pd.Series(0, index=feat.index, dtype=np.int8)
    holding = False
    for i in range(len(feat)):
        if not holding and cross_up.iloc[i] and rsi_ok.iloc[i] \
                and (confirmed.iloc[i] or patterns.iloc[i] > 0):
            holding = True
        elif holding and cross_down.iloc[i]:
            holding = False
        sig.iloc[i] = 1 if holding else 0
    return sig


def bollinger_signal(feat: pd.DataFrame) -> pd.Series:
    """Bollinger mean reversion + squeeze breakout.

    Mean reversion: buy a close below the lower band with oversold RSI or a
    bullish reversal candle; exit at the middle band. Breakout: buy a close
    above the upper band out of a volatility squeeze on strong volume; exit
    when price loses the middle band.
    """
    patterns = pattern_score(feat)
    squeeze = feat["bb_bandwidth"] < feat["bb_bandwidth"].rolling(120).quantile(0.25)
    rev_entry = (feat["Close"] < feat["bb_lower"]) & \
        ((feat["rsi"] * 100 < config.RSI_OVERSOLD) | (patterns > 0))
    brk_entry = (feat["Close"] > feat["bb_upper"]) & squeeze.shift(1, fill_value=False) & \
        (feat["vol_ratio"] > 1.5)

    sig = pd.Series(0, index=feat.index, dtype=np.int8)
    holding = None  # None | "reversion" | "breakout"
    for i in range(len(feat)):
        close, mid = feat["Close"].iloc[i], feat["bb_mid"].iloc[i]
        if holding == "reversion" and close >= mid:
            holding = None
        elif holding == "breakout" and close < mid:
            holding = None
        if holding is None:
            if brk_entry.iloc[i]:
                holding = "breakout"
            elif rev_entry.iloc[i]:
                holding = "reversion"
        sig.iloc[i] = 1 if holding else 0
    return sig


def ai_signal_series(feat: pd.DataFrame, model, scaler, seq_len: int) -> pd.DataFrame:
    """Model outputs for every bar that has a full lookback window.

    Returns a frame with `up_prob`, `pred_ret` aligned to feat's index
    (NaN before the first full window).
    """
    X, _, _, dates = make_sequences(feat, seq_len=seq_len)
    X = apply_scaler(scaler, X)
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            pr, up = model.predict(torch.from_numpy(X[i:i + 512]))
            preds.append(pr.numpy())
            probs.append(up.numpy())
    out = pd.DataFrame(
        {"pred_ret": np.concatenate(preds), "up_prob": np.concatenate(probs)},
        index=dates,
    )
    return out.reindex(feat.index)


def ai_signal(feat: pd.DataFrame, model, scaler, seq_len: int) -> pd.Series:
    """Long while the model's up-probability stays above the buy threshold."""
    ai = ai_signal_series(feat, model, scaler, seq_len)
    sig = pd.Series(0, index=feat.index, dtype=np.int8)
    holding = False
    for i in range(len(feat)):
        p = ai["up_prob"].iloc[i]
        if np.isnan(p):
            continue
        if not holding and p >= config.AI_BUY_PROB:
            holding = True
        elif holding and p <= config.AI_SELL_PROB:
            holding = False
        sig.iloc[i] = 1 if holding else 0
    return sig


def combined_signal(feat: pd.DataFrame, model=None, scaler=None,
                    seq_len: int = None) -> pd.Series:
    """Ensemble: AI vote (double weight) + EMA trend + Bollinger position +
    candlestick patterns, gated by the EMA50 regime filter.

    Enter on score >= 2 in an uptrend with RSI in the 45-70 momentum band;
    exit on score <= -1 or trend break.
    Falls back to technicals-only voting when no model is supplied.
    """
    patterns = pattern_score(feat).clip(-1, 1)
    trend = np.sign(feat["ema_gap"]).fillna(0)
    regime = (feat["Close"] > feat["ema50"]).astype(int)  # only buy above EMA50
    rsi_ok = rsi_momentum_band(feat)
    bb_vote = pd.Series(0.0, index=feat.index)
    bb_vote[feat["bb_pct_b"] < 0.05] = 1
    bb_vote[feat["bb_pct_b"] > 0.95] = -1

    if model is not None:
        ai = ai_signal_series(feat, model, scaler, seq_len or config.SEQ_LEN)
        ai_vote = pd.Series(0.0, index=feat.index)
        ai_vote[ai["up_prob"] >= config.AI_BUY_PROB] = 1
        ai_vote[ai["up_prob"] <= config.AI_SELL_PROB] = -1
        score = 2 * ai_vote + trend + bb_vote + patterns
    else:
        score = 2 * trend + bb_vote + patterns

    sig = pd.Series(0, index=feat.index, dtype=np.int8)
    holding = False
    for i in range(len(feat)):
        if not holding and score.iloc[i] >= 2 and regime.iloc[i] and rsi_ok.iloc[i]:
            holding = True
        elif holding and (score.iloc[i] <= -1 or not regime.iloc[i]):
            holding = False
        sig.iloc[i] = 1 if holding else 0
    return sig


def get_signal(name: str, feat: pd.DataFrame, model=None, scaler=None,
               seq_len: int = None) -> pd.Series:
    if name == "ema_crossover":
        return ema_crossover_signal(feat)
    if name == "bollinger":
        return bollinger_signal(feat)
    if name == "ai":
        if model is None:
            raise ValueError("'ai' strategy needs a trained model")
        return ai_signal(feat, model, scaler, seq_len or config.SEQ_LEN)
    if name == "combined":
        return combined_signal(feat, model, scaler, seq_len)
    raise ValueError(f"Unknown strategy '{name}'. Choose from {STRATEGIES}")
