"""Central configuration for the Indian stock AI predictor."""

# Default NSE tickers (Yahoo Finance format: SYMBOL.NS)
NIFTY_TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS",
    "BAJFINANCE.NS", "SUNPHARMA.NS", "TATAMOTORS.NS", "WIPRO.NS", "ONGC.NS",
]

# --- Data ---
HISTORY_PERIOD = "5y"          # history pulled for training
CACHE_DIR = "data/cache"       # downloaded OHLCV cache (CSV)
CACHE_MAX_AGE_HOURS = 12       # re-download if cache older than this

# --- Features / model ---
SEQ_LEN = 60                   # lookback window (trading days) fed to the RNN
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
BIDIRECTIONAL = True

# --- Training ---
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
VAL_SPLIT = 0.2                # chronological tail used for validation
EARLY_STOP_PATIENCE = 10
CLS_LOSS_WEIGHT = 0.5          # weight of direction loss vs return loss
MODELS_DIR = "models"

# --- Signals / strategy ---
AI_BUY_PROB = 0.58             # model up-probability above this => bullish vote
AI_SELL_PROB = 0.42            # below this => bearish vote
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
# momentum entries only fire in this RSI band: above 45 the stock has real
# strength behind it, below 70 it is not yet overbought
RSI_BUY_MIN = 45
RSI_BUY_MAX = 70

# --- Backtest / risk management ---
INITIAL_CAPITAL = 1_000_000.0  # INR 10 lakh
RISK_PER_TRADE = 0.02          # risk 2% of equity per trade
ATR_STOP_MULT = 2.0            # stop-loss = entry - 2*ATR
ATR_TARGET_MULT = 3.0          # target   = entry + 3*ATR (1.5 reward:risk)
COST_PCT_PER_SIDE = 0.0012     # ~0.12%/side: STT + exchange + stamp + slippage
MAX_POSITIONS = 5              # max concurrent holdings in auto paper trading

# --- Paper trading ---
PORTFOLIO_FILE = "paper_portfolio.json"
