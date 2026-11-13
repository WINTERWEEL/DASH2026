"""Train and evaluate DL models on the configured splits.

This trainer is fixed infrastructure. Model proposals edit model.py, loss.py,
or the experiment configuration.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ...data import load_window_dataset
from ...label_boundary import split_label_views
from ...evaluate import compute_metrics, save_predictions
from .loss import build_loss
from .model import build_model

logger = logging.getLogger(__name__)

Y_TRAIN_CLIP_LOW = -0.3
Y_TRAIN_CLIP_HIGH = 0.3


class TimeSeriesDataset(Dataset):
    """One sample corresponds to one (stock, date) pair."""

    def __init__(
        self,
        x_windows: Dict[str, np.ndarray],
        window_dates: Dict[str, List[int]],
        y_series,
        w_series,
        date_start: int,
        date_end: int,
        eligible_index=None,
    ):
        self.samples: List[Tuple[str, int, int]] = []
        eligible = set(eligible_index) if eligible_index is not None else None
        for stock, dates_list in window_dates.items():
            for local_idx, date_value in enumerate(dates_list):
                if date_value < date_start or date_value > date_end:
                    continue
                if (date_value, stock) not in y_series.index:
                    continue
                if eligible is not None and (date_value, stock) not in eligible:
                    continue
                self.samples.append((stock, date_value, local_idx))
        self.x_windows = x_windows
        self.y_series = y_series
        self.w_series = w_series

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        stock, date_value, local_idx = self.samples[idx]
        x_val = torch.from_numpy(self.x_windows[stock][local_idx])
        y_val = float(self.y_series.loc[(date_value, stock)])
        w_val = float(self.w_series.loc[(date_value, stock)])
        return (
            x_val,
            torch.tensor([y_val], dtype=torch.float32),
            torch.tensor([w_val], dtype=torch.float32),
            date_value,
            stock,
        )


def _collate_fn(batch):
    xs, ys, ws, dates, stocks = zip(*batch)
    return torch.stack(xs), torch.stack(ys), torch.stack(ws), list(dates), list(stocks)


def _build_optimizer(model: torch.nn.Module, trainer_cfg: dict) -> torch.optim.Optimizer:
    opt_cfg = trainer_cfg.get("optimizer", ["Adam"])
    lr = trainer_cfg.get("learning_rate", 1e-4)
    if isinstance(opt_cfg, list):
        opt_name = opt_cfg[0]
        opt_kwargs = opt_cfg[1] if len(opt_cfg) > 1 else {}
    elif isinstance(opt_cfg, str):
        opt_name = opt_cfg
        opt_kwargs = {}
    else:
        opt_name = "Adam"
        opt_kwargs = {}
    if not isinstance(opt_kwargs, dict):
        opt_kwargs = {}
    optimizer_cls = getattr(torch.optim, opt_name, None)
    if optimizer_cls is None:
        raise ValueError(f"Unknown optimizer: {opt_name}")
    return optimizer_cls(model.parameters(), lr=lr, **opt_kwargs)


@torch.no_grad()
def _predict_all(
    model: torch.nn.Module,
    dataset: Dataset,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=_collate_fn)
    all_y, all_pred, all_w, all_dates, all_stocks = [], [], [], [], []
    for x_val, y_val, w_val, dates, stocks in loader:
        pred_val = model(x_val.to(device)).cpu().numpy().ravel()
        all_pred.append(pred_val)
        all_y.append(y_val.numpy().ravel())
        all_w.append(w_val.numpy().ravel())
        all_dates.extend(dates)
        all_stocks.extend(stocks)
    return (
        np.concatenate(all_y),
        np.concatenate(all_pred),
        np.concatenate(all_w),
        np.array(all_dates),
        all_stocks,
    )


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x_val, y_val, w_val, _, _ in loader:
        x_val = x_val.to(device)
        y_val = torch.clamp(y_val.to(device), Y_TRAIN_CLIP_LOW, Y_TRAIN_CLIP_HIGH)
        w_val = w_val.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x_val), y_val, w_val)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def _eval_epoch(model: torch.nn.Module, loader: DataLoader, loss_fn, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for x_val, y_val, w_val, _, _ in loader:
            loss = loss_fn(model(x_val.to(device)), y_val.to(device), w_val.to(device))
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def _build_split_datasets(window_data, split_cfg: dict, views, *, for_fitting=False) -> Dict[str, TimeSeriesDataset]:
    datasets = {}
    for key in ("train_range", "valid_range", "test_range"):
        value = split_cfg.get(key)
        if value is None:
            continue
        name = key.replace("_range", "")
        if for_fitting and name == "test":
            continue
        view = views[name]
        datasets[name] = TimeSeriesDataset(
            window_data.x_windows,
            window_data.window_dates,
            view.y,
            view.w,
            date_start=int(value[0]),
            date_end=int(value[1]),
            eligible_index=window_data.y.index[view.eligible_mask] if for_fitting else None,
        )
    return datasets


def run_backend(cfg: dict) -> Dict[str, Any]:
    """Run the full experiment using the DL backend."""
    trainer_cfg = cfg.get("trainer", {})
    outdir = trainer_cfg.get("outdir", cfg.get("outdir", "output"))
    os.makedirs(outdir, exist_ok=True)

    window_data = load_window_dataset(cfg)
    batch_size = trainer_cfg.get("batch_size", 2048)
    max_epoch = trainer_cfg.get("max_epoch", 100)
    device_id = str(trainer_cfg.get("device_id", "0"))
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    input_size = len(window_data.feature_cols)
    lookback = cfg["dataset"].get("lookback_window", 10)

    all_logs: List[Dict[str, Any]] = []
    for split_idx, split_cfg in enumerate(cfg["dataset"]["splits"], start=1):
        split_name = f"split_{split_idx}"
        logger.info("===== %s =====", split_name)
        views = split_label_views(window_data.y, window_data.w, window_data.available_on, split_cfg, cfg["dataset"])
        datasets = _build_split_datasets(window_data, split_cfg, views)
        fitting = _build_split_datasets(window_data, split_cfg, views, for_fitting=True)
        train_loader = DataLoader(
            fitting["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=_collate_fn,
            drop_last=False,
        )
        valid_loader = DataLoader(
            fitting["valid"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=_collate_fn,
        )

        model = build_model(cfg, input_size=input_size, lookback=lookback).to(device)
        optimizer = _build_optimizer(model, trainer_cfg)
        loss_fn = build_loss(trainer_cfg.get("loss_fn", "mse"))

        es_cfg = trainer_cfg.get("earlystop_config", {})
        patience = es_cfg.get("patience", 5) if es_cfg.get("enable", True) else max_epoch
        es_mode = es_cfg.get("mode", "min")
        best_val = float("inf") if es_mode == "min" else float("-inf")
        best_state = None
        wait = 0
        epoch_logs = []
        start_time = time.time()

        for epoch in range(1, max_epoch + 1):
            train_loss = _train_one_epoch(model, train_loader, optimizer, loss_fn, device)
            val_loss = _eval_epoch(model, valid_loader, loss_fn, device)
            epoch_logs.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            improved = (es_mode == "min" and val_loss < best_val) or (es_mode == "max" and val_loss > best_val)
            if improved:
                best_val = val_loss
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(device)

        log: Dict[str, Any] = {
            "split": split_name,
            "model_family": cfg["model"]["family"],
            "epochs_trained": len(epoch_logs),
            "best_val_loss": best_val,
            "train_time_sec": round(time.time() - start_time, 2),
            "epoch_logs": epoch_logs,
            "label_boundary": {name: view.audit for name, view in views.items()},
        }

        split_dir = os.path.join(outdir, "fit", split_name)
        for ds_name, ds_value in datasets.items():
            y_true, y_pred, w_arr, dates_arr, stocks_arr = _predict_all(model, ds_value, batch_size, device)
            save_predictions(y_true, y_pred, w_arr, dates_arr, np.array(stocks_arr), os.path.join(split_dir, ds_name))
            log[f"{ds_name}_metrics"] = compute_metrics(y_true, y_pred, w_arr, dates_arr, np.array(stocks_arr))

        all_logs.append(log)
        del model, optimizer
        torch.cuda.empty_cache()

    return {"outdir": outdir, "split_logs": all_logs}
