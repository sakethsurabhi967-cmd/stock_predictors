"""Training loop: chronological split, joint loss, early stopping."""

import json
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from src.data_loader import load_ohlcv, normalize_ticker
from src.features import (FEATURE_COLUMNS, apply_scaler, build_feature_frame,
                          fit_scaler, make_sequences)
from src.model import StockRNN


def model_dir(ticker: str) -> str:
    return os.path.join(config.MODELS_DIR, normalize_ticker(ticker).replace(".", "_"))


def train(ticker: str, epochs: int = None, csv: str = None, offline: bool = False,
          seed: int = 42, verbose: bool = True) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    epochs = epochs or config.EPOCHS
    ticker = normalize_ticker(ticker)

    ohlcv = load_ohlcv(ticker, csv=csv, offline=offline)
    feat = build_feature_frame(ohlcv)
    X, y_ret, y_dir, _ = make_sequences(feat)
    if len(X) < 200:
        raise ValueError(f"Only {len(X)} sequences for {ticker}; need more history.")

    # chronological split - never shuffle across the time boundary
    split = int(len(X) * (1 - config.VAL_SPLIT))
    scaler = fit_scaler(X[:split])
    X_train, X_val = apply_scaler(scaler, X[:split]), apply_scaler(scaler, X[split:])
    yr_train, yr_val = y_ret[:split], y_ret[split:]
    yd_train, yd_val = y_dir[:split], y_dir[split:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(yr_train),
                      torch.from_numpy(yd_train)),
        batch_size=config.BATCH_SIZE, shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val)
    yr_val_t, yd_val_t = torch.from_numpy(yr_val), torch.from_numpy(yd_val)

    model = StockRNN(n_features=len(FEATURE_COLUMNS))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5,
                                                           patience=4)
    mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
    # returns are small numbers; rescale so both loss terms are comparable
    ret_scale = max(float(np.std(yr_train)), 1e-4)

    best_val, best_state, patience = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yrb, ydb in train_loader:
            optimizer.zero_grad()
            pred_ret, dir_logit = model(xb)
            loss = mse(pred_ret / ret_scale, yrb / ret_scale) \
                + config.CLS_LOSS_WEIGHT * bce(dir_logit, ydb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(X_train)

        model.eval()
        with torch.no_grad():
            pred_ret, dir_logit = model(X_val_t)
            val_loss = (mse(pred_ret / ret_scale, yr_val_t / ret_scale)
                        + config.CLS_LOSS_WEIGHT * bce(dir_logit, yd_val_t)).item()
            val_acc = ((torch.sigmoid(dir_logit) > 0.5).float() == yd_val_t
                       ).float().mean().item()
        scheduler.step(val_loss)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}  train {train_loss:.4f}  "
                  f"val {val_loss:.4f}  dir-acc {val_acc:.2%}")

        if val_loss < best_val - 1e-5:
            best_val, patience = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_acc = val_acc
        else:
            patience += 1
            if patience >= config.EARLY_STOP_PATIENCE:
                if verbose:
                    print(f"  early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)

    out_dir = model_dir(ticker)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    meta = {
        "ticker": ticker,
        "seq_len": config.SEQ_LEN,
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "val_loss": best_val,
        "val_direction_accuracy": best_acc,
        "train_sequences": int(split),
        "val_sequences": int(len(X) - split),
        "last_train_date": str(feat.index[-1].date()),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if verbose:
        print(f"  saved to {out_dir}/  (val direction accuracy {best_acc:.2%})")
    return meta


def load_trained(ticker: str):
    """Load (model, scaler, meta) saved by train(); raises if not trained."""
    out_dir = model_dir(ticker)
    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"No trained model for {ticker}. Run: python main.py train --ticker {ticker}")
    with open(meta_path) as f:
        meta = json.load(f)
    with open(os.path.join(out_dir, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    model = StockRNN(n_features=meta["n_features"])
    model.load_state_dict(torch.load(os.path.join(out_dir, "model.pt"),
                                     map_location="cpu"))
    model.eval()
    return model, scaler, meta
