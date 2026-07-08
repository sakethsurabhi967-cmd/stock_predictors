"""Inference: next-day prediction plus a human-readable technical snapshot."""

import numpy as np
import torch

import config
from src.data_loader import load_ohlcv, normalize_ticker
from src.features import latest_window
from src.train import load_trained


def predict_next_day(ticker: str, csv: str = None, offline: bool = False) -> dict:
    """Predict tomorrow's move and combine it with the indicator state."""
    ticker = normalize_ticker(ticker)
    model, scaler, meta = load_trained(ticker)
    ohlcv = load_ohlcv(ticker, csv=csv, offline=offline)

    X, feat = latest_window(ohlcv, scaler, seq_len=meta["seq_len"])
    with torch.no_grad():
        pred_ret, up_prob = model.predict(torch.from_numpy(X))
    pred_ret = float(pred_ret[0])
    up_prob = float(up_prob[0])

    last = feat.iloc[-1]
    close = float(last["Close"])
    expected_close = close * float(np.exp(pred_ret))

    # AI vote + technical confirmations => final call
    if up_prob >= config.AI_BUY_PROB:
        ai_vote = 1
    elif up_prob <= config.AI_SELL_PROB:
        ai_vote = -1
    else:
        ai_vote = 0
    trend_vote = 1 if last["ema_gap"] > 0 else -1
    bb_vote = -1 if last["bb_pct_b"] > 1.0 else (1 if last["bb_pct_b"] < 0.0 else 0)
    votes = ai_vote * 2 + trend_vote + bb_vote
    signal = "BUY" if votes >= 2 else ("SELL" if votes <= -2 else "HOLD")

    # RSI momentum filter: only buy when RSI is in the 45-70 band —
    # strong enough to have momentum, not yet overbought
    rsi_value = float(last["rsi"]) * 100
    rsi_in_buy_band = config.RSI_BUY_MIN <= rsi_value <= config.RSI_BUY_MAX
    if signal == "BUY" and not rsi_in_buy_band:
        signal = "HOLD"

    return {
        "ticker": ticker,
        "as_of": str(feat.index[-1].date()),
        "last_close": round(close, 2),
        "predicted_return_pct": round(pred_ret * 100, 3),
        "predicted_close": round(expected_close, 2),
        "up_probability": round(up_prob, 4),
        "signal": signal,
        "model_val_direction_accuracy": round(meta["val_direction_accuracy"], 4),
        "technicals": {
            "ema9": round(float(last["ema9"]), 2),
            "ema21": round(float(last["ema21"]), 2),
            "ema_trend": "bullish" if last["ema_gap"] > 0 else "bearish",
            "rsi": round(rsi_value, 1),
            "rsi_in_buy_band_45_70": rsi_in_buy_band,
            "bb_pct_b": round(float(last["bb_pct_b"]), 3),
            "atr_pct": round(float(last["atr_pct"]) * 100, 2),
            "volume_ratio_20d": round(float(last["vol_ratio"]), 2),
        },
        "risk_plan": {
            "stop_loss": round(close - config.ATR_STOP_MULT * float(last["atr"]), 2),
            "target": round(close + config.ATR_TARGET_MULT * float(last["atr"]), 2),
        },
    }
