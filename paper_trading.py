"""Paper trading engine - simulated trading with NO broker API.

Fills happen at the latest available market price (Yahoo Finance quote, or
cached/CSV data offline) with realistic Indian equity delivery costs. The
portfolio persists to a local JSON file, so positions and P&L survive across
runs. `auto` mode scans a watchlist, asks the trained AI + strategies for
signals, and places risk-managed orders by itself.
"""

import json
import os
from datetime import datetime

import config
from src.data_loader import latest_price, load_ohlcv, normalize_ticker
from src.features import build_feature_frame
from src.predict import predict_next_day


class PaperTradingEngine:
    def __init__(self, portfolio_file: str = None, offline: bool = False):
        self.path = portfolio_file or config.PORTFOLIO_FILE
        self.offline = offline
        self.state = self._load()

    # ---------- persistence ----------
    def _load(self) -> dict:
        if os.path.exists(self.path):
            with open(self.path) as f:
                return json.load(f)
        return {
            "cash": config.INITIAL_CAPITAL,
            "initial_capital": config.INITIAL_CAPITAL,
            "positions": {},   # ticker -> {qty, avg_price, stop_loss, target}
            "history": [],     # every executed order
            "created": datetime.now().isoformat(timespec="seconds"),
        }

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.state, f, indent=2)

    def reset(self, capital: float = None):
        if os.path.exists(self.path):
            os.remove(self.path)
        self.state = self._load()
        if capital:
            self.state["cash"] = self.state["initial_capital"] = capital
        self._save()
        print(f"Portfolio reset. Cash: Rs {self.state['cash']:,.2f}")

    # ---------- orders ----------
    def _record(self, **order):
        order["time"] = datetime.now().isoformat(timespec="seconds")
        self.state["history"].append(order)

    def buy(self, ticker: str, qty: int = None, amount: float = None,
            stop_loss: float = None, target: float = None) -> dict:
        """Market buy. Give qty, or amount (INR) to size automatically."""
        ticker = normalize_ticker(ticker)
        price = latest_price(ticker, offline=self.offline)
        cost_price = price * (1 + config.COST_PCT_PER_SIDE)
        if qty is None:
            if not amount:
                raise ValueError("Provide qty or amount")
            qty = int(amount / cost_price)
        if qty <= 0:
            raise ValueError("Quantity must be positive")
        total = qty * cost_price
        if total > self.state["cash"]:
            raise ValueError(f"Insufficient cash: need Rs {total:,.2f}, "
                             f"have Rs {self.state['cash']:,.2f}")

        self.state["cash"] -= total
        pos = self.state["positions"].get(ticker, {"qty": 0, "avg_price": 0.0})
        new_qty = pos["qty"] + qty
        pos["avg_price"] = (pos["avg_price"] * pos["qty"] + price * qty) / new_qty
        pos["qty"] = new_qty
        if stop_loss:
            pos["stop_loss"] = round(stop_loss, 2)
        if target:
            pos["target"] = round(target, 2)
        self.state["positions"][ticker] = pos
        self._record(side="BUY", ticker=ticker, qty=qty, price=round(price, 2),
                     value=round(total, 2))
        self._save()
        print(f"BOUGHT {qty} x {ticker} @ Rs {price:,.2f}  "
              f"(cost incl. charges Rs {total:,.2f})")
        return {"ticker": ticker, "qty": qty, "price": price}

    def sell(self, ticker: str, qty: int = None) -> dict:
        """Market sell (defaults to the full position)."""
        ticker = normalize_ticker(ticker)
        pos = self.state["positions"].get(ticker)
        if not pos or pos["qty"] <= 0:
            raise ValueError(f"No position in {ticker}")
        qty = qty or pos["qty"]
        qty = min(qty, pos["qty"])
        price = latest_price(ticker, offline=self.offline)
        proceeds = qty * price * (1 - config.COST_PCT_PER_SIDE)
        pnl = proceeds - qty * pos["avg_price"] * (1 + config.COST_PCT_PER_SIDE)

        self.state["cash"] += proceeds
        pos["qty"] -= qty
        if pos["qty"] == 0:
            del self.state["positions"][ticker]
        self._record(side="SELL", ticker=ticker, qty=qty, price=round(price, 2),
                     value=round(proceeds, 2), pnl=round(pnl, 2))
        self._save()
        print(f"SOLD {qty} x {ticker} @ Rs {price:,.2f}  "
              f"P&L Rs {pnl:+,.2f}")
        return {"ticker": ticker, "qty": qty, "price": price, "pnl": pnl}

    # ---------- monitoring ----------
    def check_exits(self):
        """Enforce saved stop-loss/target levels against current prices."""
        for ticker, pos in list(self.state["positions"].items()):
            price = latest_price(ticker, offline=self.offline)
            if pos.get("stop_loss") and price <= pos["stop_loss"]:
                print(f"[exit] {ticker} hit stop-loss {pos['stop_loss']}")
                self.sell(ticker)
            elif pos.get("target") and price >= pos["target"]:
                print(f"[exit] {ticker} hit target {pos['target']}")
                self.sell(ticker)

    def status(self) -> dict:
        positions, pos_value = [], 0.0
        for ticker, pos in self.state["positions"].items():
            price = latest_price(ticker, offline=self.offline)
            value = pos["qty"] * price
            pos_value += value
            positions.append({
                "ticker": ticker, "qty": pos["qty"],
                "avg_price": round(pos["avg_price"], 2),
                "last_price": round(price, 2),
                "value": round(value, 2),
                "unrealized_pnl": round(value - pos["qty"] * pos["avg_price"], 2),
                "stop_loss": pos.get("stop_loss"), "target": pos.get("target"),
            })
        equity = self.state["cash"] + pos_value
        realized = sum(h.get("pnl", 0) for h in self.state["history"])
        report = {
            "cash": round(self.state["cash"], 2),
            "positions_value": round(pos_value, 2),
            "total_equity": round(equity, 2),
            "total_return_pct": round(
                (equity / self.state["initial_capital"] - 1) * 100, 2),
            "realized_pnl": round(realized, 2),
            "positions": positions,
            "num_orders": len(self.state["history"]),
        }
        return report

    def print_status(self):
        s = self.status()
        print(f"\n=== Paper Portfolio ({self.path}) ===")
        print(f"  Cash            : Rs {s['cash']:>14,.2f}")
        print(f"  Positions value : Rs {s['positions_value']:>14,.2f}")
        print(f"  Total equity    : Rs {s['total_equity']:>14,.2f}  "
              f"({s['total_return_pct']:+.2f}%)")
        print(f"  Realized P&L    : Rs {s['realized_pnl']:>14,.2f}  "
              f"({s['num_orders']} orders)")
        if s["positions"]:
            print("  Holdings:")
            for p in s["positions"]:
                sl = f" SL {p['stop_loss']}" if p["stop_loss"] else ""
                tg = f" TG {p['target']}" if p["target"] else ""
                print(f"    {p['ticker']:<16} {p['qty']:>6} @ {p['avg_price']:>10,.2f}"
                      f"  now {p['last_price']:>10,.2f}"
                      f"  P&L {p['unrealized_pnl']:>+12,.2f}{sl}{tg}")
        else:
            print("  Holdings: none")

    # ---------- AI-driven auto trading ----------
    def auto_trade(self, tickers: list):
        """One scan cycle: enforce exits, then act on AI+strategy signals.

        Run this once per day after market close (or via cron/Task Scheduler).
        Only tickers with a trained model are considered.
        """
        print(f"[auto] scanning {len(tickers)} tickers "
              f"({datetime.now():%Y-%m-%d %H:%M})")
        self.check_exits()

        for ticker in tickers:
            ticker = normalize_ticker(ticker)
            try:
                pred = predict_next_day(ticker, offline=self.offline)
            except FileNotFoundError:
                print(f"  {ticker:<16} skipped (no trained model)")
                continue
            except Exception as exc:
                print(f"  {ticker:<16} error: {exc}")
                continue

            held = ticker in self.state["positions"]
            print(f"  {ticker:<16} {pred['signal']:<4} "
                  f"up_prob {pred['up_probability']:.2f}  "
                  f"pred {pred['predicted_return_pct']:+.2f}%")

            if pred["signal"] == "SELL" and held:
                self.sell(ticker)
            elif pred["signal"] == "BUY" and not held:
                if len(self.state["positions"]) >= config.MAX_POSITIONS:
                    continue
                equity = self.status()["total_equity"]
                price = pred["last_close"]
                risk_per_share = price - pred["risk_plan"]["stop_loss"]
                if risk_per_share <= 0:
                    continue
                qty = int(min(equity * config.RISK_PER_TRADE / risk_per_share,
                              self.state["cash"] * 0.95 / price))
                if qty > 0:
                    self.buy(ticker, qty=qty,
                             stop_loss=pred["risk_plan"]["stop_loss"],
                             target=pred["risk_plan"]["target"])
        self.print_status()
