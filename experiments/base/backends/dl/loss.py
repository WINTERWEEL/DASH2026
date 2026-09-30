"""Differentiable losses, editable by model proposals.

Each loss follows loss_fn(y_pred, y_true, weight) and returns a scalar tensor.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    loss = (y_pred - y_true) ** 2
    return (loss * weight).sum() / weight.sum().clamp(min=1e-8)


def ic_loss(y_pred: torch.Tensor, y_true: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Negative Pearson correlation, used as a minimisation objective."""
    mask = weight.squeeze() > 0
    if mask.sum() < 30:
        return mse_loss( y_pred, y_true, weight)
    pred_val = y_pred.squeeze()[mask]
    y_val = y_true.squeeze()[mask]
    pred_val = pred_val - pred_val.mean()
    y_val = y_val - y_val.mean()
    pred_std = pred_val.norm()
    y_std = y_val.norm()
    if pred_std < 1e-6 or y_std < 1e-6:
        return mse_loss(y_pred, y_true, weight)
    corr = (pred_val * y_val).sum() / (pred_std * y_std)
    return -corr


def huber_loss(y_pred: torch.Tensor, y_true: torch.Tensor, weight: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    loss = F.huber_loss(y_pred, y_true, reduction="none", delta=delta)
    return (loss * weight).sum() / weight.sum().clamp(min=1e-8)


LOSS_REGISTRY = {
    "mse": mse_loss,
    "icloss": ic_loss,
    "huber": huber_loss,
}


def build_loss(name: str):
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(LOSS_REGISTRY.keys())}")
    return LOSS_REGISTRY[name]
