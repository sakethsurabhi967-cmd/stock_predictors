"""RNN architecture: stacked bidirectional LSTM with additive attention.

Two heads trained jointly:
  - regression: next-day log return (magnitude information)
  - classification: probability the next day closes up (direction signal)

Attention pooling over the sequence consistently beats last-hidden-state
readout for noisy financial series, and the direction head gives a
calibrated probability the strategies can threshold.
"""

import torch
import torch.nn as nn

import config


class Attention(nn.Module):
    """Additive (Bahdanau-style) attention pooling over time steps."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, h):                     # h: [B, T, D]
        weights = self.score(torch.tanh(self.proj(h)))      # [B, T, 1]
        weights = torch.softmax(weights, dim=1)
        return (weights * h).sum(dim=1)       # [B, D]


class StockRNN(nn.Module):
    def __init__(self, n_features: int,
                 hidden_size: int = config.HIDDEN_SIZE,
                 num_layers: int = config.NUM_LAYERS,
                 dropout: float = config.DROPOUT,
                 bidirectional: bool = config.BIDIRECTIONAL):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.attention = Attention(out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.head_ret = nn.Sequential(
            nn.Linear(out_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.head_dir = nn.Sequential(
            nn.Linear(out_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x):                     # x: [B, T, F]
        h, _ = self.lstm(x)
        pooled = self.dropout(self.norm(self.attention(h)))
        pred_ret = self.head_ret(pooled).squeeze(-1)         # next-day log return
        dir_logit = self.head_dir(pooled).squeeze(-1)        # up/down logit
        return pred_ret, dir_logit

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        pred_ret, dir_logit = self.forward(x)
        return pred_ret, torch.sigmoid(dir_logit)
