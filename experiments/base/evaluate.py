"""Shared prediction export and evaluation.

Export predictions for all rows. Apply sample weights only when aggregating
metrics. These interfaces stay fixed across model proposals.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

EPS = 1e-9
MIN_OBS = 30


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    w: np.ndarray,
    dates: np.ndarray,
    stocks: np.ndarray,
) -> Dict[str, Optional[float]]:
    """Compute daily IC / Rank-IC / ICIR. Prediction rows are not filtered here; only metric aggregation uses weight == 1."""
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_code": stocks,
            "y": y_true,
            "yhat": y_pred,
            "weight": w,
        }
    )
    daily_ic, daily_rank_ic = [], []
    for _, group in df.groupby("date"):
        group = group[group["weight"] == 1][["y", "yhat"]].dropna()
        if len(group) < MIN_OBS:
            continue
        y_val = group["y"].astype(float)
        pred_val = group["yhat"].astype(float)
        if y_val.std(ddof=0) < EPS or pred_val.std(ddof=0) < EPS:
            continue
        ic = float(pred_val.corr(y_val, method="pearson"))
        rank_ic = float(pred_val.corr(y_val, method="spearman"))
        if np.isfinite(ic):
            daily_ic.append(ic)
        if np.isfinite(rank_ic):
            daily_rank_ic.append(rank_ic)

    def _mean(values):
        return float(np.nanmean(values)) if values else None

    def _ir(values):
        if not values:
            return None
        mean_val = float(np.nanmean(values))
        std_val = float(np.std(values, ddof=0))
        return float(mean_val / std_val) if abs(std_val) > EPS else None

    return {
        "ic_mean": _mean(daily_ic),
        "rank_ic_mean": _mean(daily_rank_ic),
        "icir": _ir(daily_ic),
        "rank_icir": _ir(daily_rank_ic),
    }


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    w: np.ndarray,
    dates: np.ndarray,
    stocks: np.ndarray,
    out_dir: str,
) -> None:
    """Save one prediction CSV per date."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(
        {
            "date": dates,
            "stock_code": stocks,
            "yhat": y_pred,
            "y": y_true,
            "weight": w,
        }
    )
    for date_value, group in df.groupby("date"):
        group[["date", "stock_code", "yhat", "y", "weight"]].to_csv(
            os.path.join(out_dir, f"{int(date_value)}.csv"),
            index=False,
        )
