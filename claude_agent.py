"""Claude AI trading agent - autonomous decision-making, no human in the loop.

For each scan cycle the agent:
  1. gathers the RNN prediction, technicals, candlestick state, and RSI band
     for every watched ticker, plus the current paper portfolio,
  2. sends everything to Claude (Anthropic API) which weighs the evidence and
     returns structured BUY/SELL/HOLD decisions with sizing and risk levels,
  3. validates each decision against hard risk limits and executes it in the
     paper-trading engine.

Claude decides; the code enforces guardrails (long-only, max positions,
cash limits, ATR-derived stops). Requires Anthropic API credentials —
set ANTHROPIC_API_KEY, or log in once with `ant auth login`.
"""

import json
from datetime import datetime

import anthropic

import config
from src.data_loader import normalize_ticker
from src.paper_trading import PaperTradingEngine
from src.predict import predict_next_day

MODEL = "claude-opus-4-8"

SYSTEM_PROMPT = """You are an autonomous trading agent managing a simulated (paper) \
portfolio of Indian NSE stocks. You receive, for each candidate stock, the output of \
a per-stock LSTM model (predicted next-day return and up-probability with its \
validation accuracy), technical indicators (EMA 9/21 trend, RSI, Bollinger %B, ATR, \
volume ratio), and the current portfolio state.

Decide BUY, SELL, or HOLD for each ticker. Rules you must follow:
- Long-only cash-market trading: SELL only closes an existing position.
- Only BUY when multiple signals agree (AI up-probability, EMA trend, RSI in the \
45-70 momentum band, healthy volume). When evidence is mixed or the model's \
validation accuracy is near 50%, prefer HOLD - capital preservation beats activity.
- Respect risk management: size positions so a stop-out loses roughly the stated \
risk_per_trade of equity; never suggest more than max_positions concurrent holdings.
- SELL positions whose thesis broke (trend flipped bearish, AI turned bearish, \
or price near/below the stop).
- allocation_pct is the % of total equity to deploy on a BUY (keep it <= 20).
- Be decisive but conservative; explain each decision in one or two sentences."""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "action": {"type": "string", "enum": ["BUY", "SELL", "HOLD"]},
                    "allocation_pct": {
                        "type": "number",
                        "description": "% of total equity to deploy (BUY only, <= 20)",
                    },
                    "stop_loss": {"type": ["number", "null"]},
                    "target": {"type": ["number", "null"]},
                    "confidence": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "reasoning": {"type": "string"},
                },
                "required": ["ticker", "action", "allocation_pct", "stop_loss",
                             "target", "confidence", "reasoning"],
                "additionalProperties": False,
            },
        },
        "market_view": {
            "type": "string",
            "description": "One-paragraph overall read of the scanned stocks",
        },
    },
    "required": ["decisions", "market_view"],
    "additionalProperties": False,
}


class ClaudeTradingAgent:
    def __init__(self, engine: PaperTradingEngine = None, model: str = MODEL,
                 offline: bool = False):
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY / `ant auth login`
        self.model = model
        self.offline = offline
        self.engine = engine or PaperTradingEngine(offline=offline)

    # ---------- 1. gather ----------
    def gather_context(self, tickers: list) -> dict:
        """Collect model predictions + technicals + portfolio into one payload."""
        candidates = []
        for ticker in tickers:
            ticker = normalize_ticker(ticker)
            try:
                candidates.append(predict_next_day(ticker, offline=self.offline))
            except FileNotFoundError:
                print(f"  {ticker:<16} skipped (no trained model - run "
                      f"`python main.py train --ticker {ticker}` first)")
            except Exception as exc:
                print(f"  {ticker:<16} skipped ({exc})")
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "portfolio": self.engine.status(),
            "risk_limits": {
                "risk_per_trade": config.RISK_PER_TRADE,
                "max_positions": config.MAX_POSITIONS,
                "rsi_buy_band": [config.RSI_BUY_MIN, config.RSI_BUY_MAX],
            },
            "candidates": candidates,
        }

    # ---------- 2. decide ----------
    def decide(self, context: dict) -> dict:
        """One API call: Claude returns validated JSON decisions."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            output_config={"format": {"type": "json_schema",
                                      "schema": DECISION_SCHEMA}},
            messages=[{
                "role": "user",
                "content": "Here is the current market and portfolio data. "
                           "Make your trading decisions.\n\n"
                           + json.dumps(context, indent=2, default=str),
            }],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined this request; no trades executed.")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)

    # ---------- 3. execute (with guardrails) ----------
    def execute(self, decisions: dict, dry_run: bool = False):
        print(f"\n[claude-agent] market view: {decisions.get('market_view', '')}\n")
        for d in decisions.get("decisions", []):
            ticker = normalize_ticker(d["ticker"])
            action = d["action"]
            held = ticker in self.engine.state["positions"]
            print(f"  {ticker:<16} {action:<4} ({d['confidence']}) {d['reasoning']}")
            if dry_run:
                continue
            try:
                if action == "SELL" and held:
                    self.engine.sell(ticker)
                elif action == "BUY" and not held:
                    self._guarded_buy(ticker, d)
            except Exception as exc:
                print(f"    -> not executed: {exc}")

    def _guarded_buy(self, ticker: str, decision: dict):
        """Execute a BUY within hard limits regardless of what Claude asked for."""
        if len(self.engine.state["positions"]) >= config.MAX_POSITIONS:
            print(f"    -> skipped: already at max {config.MAX_POSITIONS} positions")
            return
        equity = self.engine.status()["total_equity"]
        alloc_pct = min(max(float(decision.get("allocation_pct") or 0), 0), 20)
        if alloc_pct <= 0:
            print("    -> skipped: zero allocation")
            return
        budget = min(equity * alloc_pct / 100, self.engine.state["cash"] * 0.95)
        pred = predict_next_day(ticker, offline=self.offline)
        price = pred["last_close"]
        qty = int(budget / (price * (1 + config.COST_PCT_PER_SIDE)))
        if qty <= 0:
            print("    -> skipped: allocation too small for one share")
            return
        # prefer the ATR-based risk plan; use Claude's levels only if tighter/sane
        stop = decision.get("stop_loss") or pred["risk_plan"]["stop_loss"]
        target = decision.get("target") or pred["risk_plan"]["target"]
        if not (0 < stop < price < target):
            stop, target = pred["risk_plan"]["stop_loss"], pred["risk_plan"]["target"]
        self.engine.buy(ticker, qty=qty, stop_loss=stop, target=target)

    # ---------- full cycle ----------
    def run(self, tickers: list, dry_run: bool = False):
        """One autonomous cycle: exits -> gather -> Claude decides -> execute."""
        print(f"[claude-agent] scanning {len(tickers)} tickers with {self.model} "
              f"({datetime.now():%Y-%m-%d %H:%M})")
        if not dry_run:
            self.engine.check_exits()  # enforce existing stops/targets first
        context = self.gather_context(tickers)
        if not context["candidates"]:
            print("[claude-agent] nothing to decide - no tickers with trained models")
            return
        try:
            decisions = self.decide(context)
        except (anthropic.AuthenticationError, TypeError):
            # the SDK raises TypeError when no credentials can be resolved
            raise SystemExit(
                "Anthropic API credentials missing or invalid. Set "
                "ANTHROPIC_API_KEY (get one at https://platform.claude.com) "
                "or run `ant auth login`, then retry.")
        except anthropic.APIConnectionError:
            raise SystemExit(
                "Could not reach the Anthropic API - check your network.")
        self.execute(decisions, dry_run=dry_run)
        if not dry_run:
            self.engine.print_status()
