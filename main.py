#!/usr/bin/env python3
"""Indian Stocks AI Predictor - CLI.

Examples:
  python main.py train    --ticker RELIANCE.NS
  python main.py predict  --ticker RELIANCE.NS
  python main.py backtest --ticker RELIANCE.NS --strategy combined
  python main.py paper buy RELIANCE.NS --qty 10
  python main.py paper status
  python main.py paper auto --tickers RELIANCE.NS TCS.NS INFY.NS
"""

import argparse
import json

import config


def main():
    parser = argparse.ArgumentParser(description="Indian Stocks AI Predictor")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--csv", help="Load OHLCV from a CSV instead of Yahoo Finance")
        p.add_argument("--offline", action="store_true",
                       help="No network: use cache/CSV, else synthetic test data")

    p = sub.add_parser("train", help="Train the RNN for a ticker")
    p.add_argument("--ticker", required=True)
    p.add_argument("--epochs", type=int, default=None)
    common(p)

    p = sub.add_parser("train-all", help="Train models for the default Nifty list")
    p.add_argument("--epochs", type=int, default=None)
    common(p)

    p = sub.add_parser("predict", help="Predict next-day move for a ticker")
    p.add_argument("--ticker", required=True)
    common(p)

    p = sub.add_parser("backtest", help="Backtest a strategy on history")
    p.add_argument("--ticker", required=True)
    p.add_argument("--strategy", default="combined",
                   choices=["ema_crossover", "bollinger", "ai", "combined"])
    p.add_argument("--capital", type=float, default=None)
    common(p)

    p = sub.add_parser("paper", help="Paper trading (no broker API)")
    paper_sub = p.add_subparsers(dest="paper_command", required=True)

    pb = paper_sub.add_parser("buy", help="Market buy")
    pb.add_argument("ticker")
    pb.add_argument("--qty", type=int)
    pb.add_argument("--amount", type=float, help="INR to invest instead of qty")
    pb.add_argument("--stop-loss", type=float)
    pb.add_argument("--target", type=float)
    common(pb)

    ps = paper_sub.add_parser("sell", help="Market sell (full position by default)")
    ps.add_argument("ticker")
    ps.add_argument("--qty", type=int)
    common(ps)

    pst = paper_sub.add_parser("status", help="Portfolio, P&L and holdings")
    common(pst)

    ph = paper_sub.add_parser("history", help="Order history")
    common(ph)

    pa = paper_sub.add_parser("auto", help="AI-driven scan-and-trade cycle")
    pa.add_argument("--tickers", nargs="+", default=config.NIFTY_TICKERS[:10])
    common(pa)

    pg = paper_sub.add_parser(
        "agent", help="Claude AI agent decides and trades autonomously")
    pg.add_argument("--tickers", nargs="+", default=config.NIFTY_TICKERS[:10])
    pg.add_argument("--dry-run", action="store_true",
                    help="Show Claude's decisions without executing them")
    pg.add_argument("--model", default=None,
                    help="Anthropic model ID (default: claude-opus-4-8)")
    common(pg)

    pr = paper_sub.add_parser("reset", help="Reset the paper portfolio")
    pr.add_argument("--capital", type=float, default=None)
    common(pr)

    args = parser.parse_args()

    if args.command == "train":
        from src.train import train
        print(f"Training {args.ticker} ...")
        train(args.ticker, epochs=args.epochs, csv=args.csv, offline=args.offline)

    elif args.command == "train-all":
        from src.train import train
        for ticker in config.NIFTY_TICKERS:
            print(f"\nTraining {ticker} ...")
            try:
                train(ticker, epochs=args.epochs, offline=args.offline)
            except Exception as exc:
                print(f"  failed: {exc}")

    elif args.command == "predict":
        from src.predict import predict_next_day
        result = predict_next_day(args.ticker, csv=args.csv, offline=args.offline)
        print(json.dumps(result, indent=2))

    elif args.command == "backtest":
        from src.backtest import print_report, run_backtest
        result = run_backtest(args.ticker, strategy=args.strategy, csv=args.csv,
                              offline=args.offline, capital=args.capital)
        print_report(result)

    elif args.command == "paper":
        from src.paper_trading import PaperTradingEngine
        engine = PaperTradingEngine(offline=args.offline)
        if args.paper_command == "buy":
            engine.buy(args.ticker, qty=args.qty, amount=args.amount,
                       stop_loss=args.stop_loss, target=args.target)
        elif args.paper_command == "sell":
            engine.sell(args.ticker, qty=args.qty)
        elif args.paper_command == "status":
            engine.print_status()
        elif args.paper_command == "history":
            for order in engine.state["history"]:
                pnl = f"  pnl {order['pnl']:+,.2f}" if "pnl" in order else ""
                print(f"{order['time']}  {order['side']:<4} {order['qty']:>6} x "
                      f"{order['ticker']:<16} @ {order['price']:>10,.2f}{pnl}")
        elif args.paper_command == "auto":
            engine.auto_trade(args.tickers)
        elif args.paper_command == "agent":
            from src.claude_agent import MODEL, ClaudeTradingAgent
            agent = ClaudeTradingAgent(engine=engine, model=args.model or MODEL,
                                       offline=args.offline)
            agent.run(args.tickers, dry_run=args.dry_run)
        elif args.paper_command == "reset":
            engine.reset(capital=args.capital)


if __name__ == "__main__":
    main()
