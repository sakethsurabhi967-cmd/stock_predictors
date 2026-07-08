# Indian Stocks AI Predictor 🇮🇳📈

AI-powered predictor and paper-trading system for Indian stocks (NSE/BSE).
A **bidirectional LSTM with attention** (RNN) is trained per stock on price,
**volume**, **candlestick patterns**, **EMA 9/21**, **Bollinger Bands**, RSI,
MACD and ATR, and combined with rule-based strategies, ATR-based risk
management, and a fully offline **paper-trading engine — no broker API and no
API keys required** (free Yahoo Finance data).

> ⚠️ **Disclaimer**: For education and research only. Past/backtested
> performance does not guarantee future results. Not investment advice.
> Always paper trade before risking real money.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ recommended. CPU is enough (a GPU just trains faster).

## Quick start

```bash
# 1. Train the RNN on 5 years of RELIANCE history (auto-downloads data)
python main.py train --ticker RELIANCE.NS

# 2. Predict tomorrow's move
python main.py predict --ticker RELIANCE.NS

# 3. Backtest the combined AI + technical strategy
python main.py backtest --ticker RELIANCE.NS --strategy combined

# 4. Paper trade (simulated, persists to paper_portfolio.json)
python main.py paper buy RELIANCE.NS --qty 10 --stop-loss 1350 --target 1550
python main.py paper status
python main.py paper sell RELIANCE.NS

# 5. Let the AI trade the paper portfolio for you (run once daily)
python main.py train-all                    # train the default Nifty list first
python main.py paper auto --tickers RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS

# 6. Or let a Claude AI agent make all the decisions (needs ANTHROPIC_API_KEY)
python main.py paper agent --tickers RELIANCE.NS TCS.NS --dry-run   # preview
python main.py paper agent --tickers RELIANCE.NS TCS.NS            # trade
```

Tickers use Yahoo format: `RELIANCE.NS` (NSE) or `RELIANCE.BO` (BSE).
Plain `RELIANCE` is treated as NSE automatically.

## The AI model

`src/model.py` — a stacked **bidirectional LSTM with additive attention
pooling** and two heads trained jointly:

- **regression head**: next-day log return (how much)
- **classification head**: probability the next day closes up (which way)

Each stock gets its own model, trained on a 60-day sliding window of
**25 features** (`src/features.py`):

| Group | Features |
|---|---|
| Price action | log return, 5-day return, high-low range, close position in range |
| EMA 9/21 | EMA9-EMA21 gap, distance of price from each EMA (+ EMA50 regime) |
| Bollinger Bands | %B, bandwidth (squeeze detection) |
| Volume | volume/20d-avg ratio, volume z-score, OBV slope |
| Momentum | RSI(14), MACD histogram, MACD cross |
| Volatility | ATR % |
| Candlesticks | doji, hammer, shooting star, engulfing, harami, piercing/dark-cloud, morning/evening star, three soldiers/crows, marubozu |

Training uses a **chronological train/validation split** (no lookahead
leakage), early stopping, gradient clipping and LR scheduling. Artifacts are
saved under `models/<TICKER>/`.

## Strategies (`--strategy`)

| Strategy | Logic |
|---|---|
| `ema_crossover` | EMA9/21 golden cross confirmed by above-average volume or a bullish candle pattern; exit on cross-down |
| `bollinger` | Mean reversion at the lower band (oversold RSI / reversal candle) + squeeze-breakout above the upper band on strong volume |
| `ai` | Long while the RNN's up-probability stays above the buy threshold |
| `combined` *(default)* | Weighted vote: AI (2x) + EMA trend + Bollinger position + candlestick score, gated by an EMA50 uptrend regime filter |

All strategies are long-only (Indian cash-market delivery).

**RSI 45–70 momentum filter**: momentum buys (EMA crossover, combined, AI
signals, `paper auto`/`paper agent`) only fire while RSI(14) is between **45
and 70** — strong enough to have real momentum, not yet overbought. The
Bollinger mean-reversion leg intentionally keeps buying oversold (RSI < 30)
dips. Tune via `RSI_BUY_MIN` / `RSI_BUY_MAX` in `config.py`.

**Risk management** (applied in backtests and auto paper trading):
2% of equity risked per trade, stop-loss at 2×ATR, target at 3×ATR,
~0.12%/side transaction costs (STT, exchange charges, stamp duty, slippage),
max 5 concurrent positions. Tune everything in `config.py`.

## Backtesting

```bash
python main.py backtest --ticker TCS.NS --strategy combined
```

Event-driven simulator: signals execute on the **next open** (no lookahead),
stops/targets are checked intraday. Reports total return, CAGR, Sharpe,
max drawdown, win rate, profit factor and a buy-and-hold comparison.

## Paper trading (no API)

`src/paper_trading.py` simulates a broker locally: market fills at the
latest Yahoo Finance price with realistic charges, stop-loss/target tracking,
and full order history. State lives in `paper_portfolio.json` — no broker
account, no API keys.

```bash
python main.py paper buy INFY --amount 50000        # size by rupee amount
python main.py paper status                         # holdings + P&L
python main.py paper history                        # every order
python main.py paper auto --tickers RELIANCE TCS    # AI scans & trades
python main.py paper reset --capital 500000         # start over
```

`paper auto` enforces saved stops/targets, asks the trained model for each
ticker's signal, and opens risk-sized positions on BUY / closes on SELL.
Schedule it once a day after market close (cron / Task Scheduler) for
hands-free simulated trading.

## Claude AI agent (fully autonomous decisions)

`python main.py paper agent` hands the decision-making to **Claude**
(Anthropic API). Each cycle the agent:

1. enforces existing stop-losses/targets,
2. gathers every candidate's RNN prediction, technicals, RSI band status and
   the portfolio state,
3. sends it all to Claude (`claude-opus-4-8`), which returns structured
   BUY/SELL/HOLD decisions with sizing, stops, targets and reasoning,
4. executes them in the paper portfolio behind hard guardrails — long-only,
   max 5 positions, allocation capped at 20% of equity, sanity-checked
   stop/target levels (falls back to the 2×/3× ATR risk plan).

Setup: `export ANTHROPIC_API_KEY=sk-ant-...` (from
[platform.claude.com](https://platform.claude.com)), or run `ant auth login`
once. Use `--dry-run` to see Claude's decisions and reasoning without
executing, and `--model` to pick a different Claude model. Schedule the same
command daily for hands-free operation. API costs apply per scan.

## Offline mode & custom data

- `--csv path.csv` — use your own OHLCV file (columns: Date, Open, High,
  Low, Close, Volume) with any command.
- Downloads are cached in `data/cache/` and reused when offline.
- `--offline` with no cache falls back to synthetic data (pipeline testing
  only — clearly not real prices).

## Project layout

```
main.py                 CLI entry point
config.py               all tunable parameters
src/data_loader.py      Yahoo Finance download + CSV cache + offline fallback
src/indicators.py       EMA 9/21, Bollinger, RSI, MACD, ATR, volume features
src/candlesticks.py     candlestick pattern detection (pure pandas)
src/features.py         feature matrix -> scaled RNN sequences
src/model.py            bidirectional LSTM + attention, dual heads
src/train.py            training loop, early stopping, model persistence
src/predict.py          next-day prediction + signal + risk plan
src/strategies.py       EMA crossover / Bollinger / AI / combined ensemble
src/backtest.py         event-driven backtester with costs and ATR stops
src/paper_trading.py    local paper-trading engine (no broker API)
src/claude_agent.py     autonomous Claude AI decision agent (Anthropic API)
```
