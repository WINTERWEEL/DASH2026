"""PyTorch model builders, editable by model proposals.

Constructors accept input_size and model-specific arguments. forward(x) receives
(batch, lookback, input_size) and returns one prediction per sample. Keep data
loading, training loops, and output handling outside this module.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRUModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout_rate: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class LSTMModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout_rate: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(hidden_size, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class MLPModel(nn.Module):
    def __init__(self, input_size: int, lookback: int = 10, hidden_size: int = 128, num_layers: int = 3, dropout_rate: float = 0.1):
        super().__init__()
        layers = []
        in_dim = input_size * lookback
        for layer_idx in range(num_layers):
            out_dim = hidden_size if layer_idx < num_layers - 1 else 1
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_idx < num_layers - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(dropout_rate))
            in_dim = out_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.size(0), -1))


class TransformerModel(nn.Module):
    def __init__(self, input_size: int, d_model: int = 64, nhead: int = 4, num_layers: int = 2, dropout_rate: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout_rate,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.Dropout(dropout_rate), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(self.proj(x))
        return self.head(encoded[:, -1, :])


MODEL_REGISTRY = {
    "gru": GRUModel,
    "lstm": LSTMModel,
    "mlp": MLPModel,
    "transformer": TransformerModel,
}


def build_model(cfg: dict, input_size: int, lookback: int) -> nn.Module:
    """Instantiate the selected DL model."""
    model_cfg = cfg["model"]
    family = model_cfg["family"].lower()
    kwargs = dict(model_cfg.get("kwargs", {}))
    kwargs["input_size"] = input_size
    if family == "mlp":
        kwargs["lookback"] = lookback
    if family not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown DL model family '{family}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[family](**kwargs)
