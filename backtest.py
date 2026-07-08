"""Event-driven backtester with ATR stops/targets and Indian trading costs."""

import numpy as np
import pandas as pd

import config
from src.data_loader import load_ohlcv, normalize_ticker
from src.features import build_feature_frame
from src.strategies import get_signal
from src.train import load_trained


def run_backtest(ticker: str, strategy: str = "combined", csv: str = None,
                 offline: bool = False, capital: float = None) -> dict:
    ticker = normalize_ticker(ticker)
    capital = capital or config.INITIAL_CAPITAL

    ohlcv = load_ohlcv(ticker, csv=csv, offline=offline)
    feat = build_feature_frame(ohlcv)

    model = scaler = None
    seq_len = config.SEQ_LEN
    if strategy in ("ai", "combined"):
        try:
            model, scaler, meta = load_trained(ticker)
            seq_len = meta["seq_len"]
        except FileNotFoundError:
            if strategy == "ai":
                raise
            print(f"[backtest] no trained model for {ticker}; "
                  f"running 'combined' with technicals only")

    signal = get_signal(strategy, feat, model, scaler, seq_len)
    return _simulate(feat, signal, capital, ticker, strategy)


def _simulate(feat: pd.DataFrame, signal: pd.Series, capital: float,
              ticker: str, strategy: str) -> dict:
    """Signals act on the NEXT open (no lookahead). ATR stop/target intraday."""
    cash, qty = capital, 0
    entry = stop = target = 0.0
    equity_curve, trades = [], []
    cost = config.COST_PCT_PER_SIDE

    opens, highs, lows, closes = (feat[c].to_numpy() for c in
                                  ["Open", "High", "Low", "Close"])
    atr_vals = feat["atr"].to_numpy()
    sig = signal.shift(1).fillna(0).to_numpy()  # yesterday's signal traded today

    def close_position(price, date, reason):
        nonlocal cash, qty
        proceeds = qty * price * (1 - cost)
        pnl = proceeds - qty * entry * (1 + cost)
        trades.append({"date": str(date.date()), "side": "SELL", "price": round(price, 2),
                       "qty": qty, "pnl": round(pnl, 2), "reason": reason})
        cash += proceeds
        qty = 0

    for i in range(len(feat)):
        date = feat.index[i]
        if qty > 0:
            # protective exits evaluated intraday before the signal
            if lows[i] <= stop:
                close_position(min(stop, opens[i]), date, "stop_loss")
            elif highs[i] >= target:
                close_position(max(target, opens[i]), date, "target")
            elif sig[i] == 0:
                close_position(opens[i], date, "signal_exit")
        if qty == 0 and sig[i] == 1 and i > 0:
            price = opens[i]
            risk_per_share = config.ATR_STOP_MULT * atr_vals[i - 1]
            if risk_per_share > 0:
                # position sized so a stop-out loses RISK_PER_TRADE of equity
                equity = cash
                shares = int(min((equity * config.RISK_PER_TRADE) / risk_per_share,
                                 equity * 0.95 / (price * (1 + cost))))
                if shares > 0:
                    qty = shares
                    entry = price
                    stop = price - risk_per_share
                    target = price + config.ATR_TARGET_MULT * atr_vals[i - 1]
                    cash -= shares * price * (1 + cost)
                    trades.append({"date": str(date.date()), "side": "BUY",
                                   "price": round(price, 2), "qty": shares})
        equity_curve.append(cash + qty * closes[i])

    if qty > 0:
        close_position(closes[-1], feat.index[-1], "end_of_backtest")
        equity_curve[-1] = cash

    equity = pd.Series(equity_curve, index=feat.index)
    return _metrics(equity, trades, capital, feat, ticker, strategy)


def _metrics(equity: pd.Series, trades: list, capital: float,
             feat: pd.DataFrame, ticker: str, strategy: str) -> dict:
    total_return = equity.iloc[-1] / capital - 1
    years = max(len(equity) / 252, 1e-9)
    cagr = (equity.iloc[-1] / capital) ** (1 / years) - 1

    daily = equity.pct_change().dropna()
    sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
    drawdown = (equity / equity.cummax() - 1).min()

    sells = [t for t in trades if t["side"] == "SELL"]
    wins = [t for t in sells if t["pnl"] > 0]
    win_rate = len(wins) / len(sells) if sells else 0.0
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in sells if t["pnl"] <= 0)
    profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")

    bh_return = feat["Close"].iloc[-1] / feat["Open"].iloc[0] - 1

    return {
        "ticker": ticker,
        "strategy": strategy,
        "period": f"{feat.index[0].date()} -> {feat.index[-1].date()}",
        "initial_capital": capital,
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "buy_hold_return_pct": round(bh_return * 100, 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "max_drawdown_pct": round(float(drawdown) * 100, 2),
        "num_trades": len(sells),
        "win_rate_pct": round(win_rate * 100, 2),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "inf",
        "trades": trades,
    }


def print_report(result: dict, show_trades: int = 5):
    r = result
    print(f"\n=== Backtest: {r['ticker']}  [{r['strategy']}]  {r['period']} ===")
    print(f"  Final equity   : Rs {r['final_equity']:>14,.2f}  "
          f"(start Rs {r['initial_capital']:,.0f})")
    print(f"  Total return   : {r['total_return_pct']:>8.2f}%   "
          f"(buy & hold {r['buy_hold_return_pct']:.2f}%)")
    print(f"  CAGR           : {r['cagr_pct']:>8.2f}%")
    print(f"  Sharpe ratio   : {r['sharpe_ratio']:>8.2f}")
    print(f"  Max drawdown   : {r['max_drawdown_pct']:>8.2f}%")
    print(f"  Trades         : {r['num_trades']}  |  win rate {r['win_rate_pct']:.1f}%  "
          f"|  profit factor {r['profit_factor']}")
    sells = [t for t in r["trades"] if t["side"] == "SELL"]
    if sells and show_trades:
        print(f"  Last {min(show_trades, len(sells))} closed trades:")
        for t in sells[-show_trades:]:
            print(f"    {t['date']}  qty {t['qty']:>6}  exit {t['price']:>10.2f}  "
                  f"pnl {t['pnl']:>12,.2f}  ({t['reason']})")
