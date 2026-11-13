"""Train and evaluate ML models on the configured splits.

This trainer is fixed infrastructure. Model proposals edit model.py or the
experiment configuration.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from ...data import load_tabular_dataset
from ...label_boundary import split_label_views
from ...evaluate import compute_metrics, save_predictions
from .model import build_model

logger = logging.getLogger(__name__)

Y_TRAIN_CLIP_LOW = -0.3
Y_TRAIN_CLIP_HIGH = 0.3


def transform_training_target(
    target: np.ndarray,
    weight: np.ndarray,
    dates: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Transform labels within each date using only the supplied split."""
    normalized_mode = str(mode or "raw").strip().lower()
    target_array = np.asarray(target, dtype=np.float64).reshape(-1)
    weight_array = np.asarray(weight, dtype=np.float64).reshape(-1)
    date_array = np.asarray(dates).reshape(-1)
    if not (len(target_array) == len(weight_array) == len(date_array)):
        raise ValueError("target, weight, and dates must have the same length")
    if normalized_mode == "raw":
        return np.clip(target_array, Y_TRAIN_CLIP_LOW, Y_TRAIN_CLIP_HIGH)
    if normalized_mode not in {"cs_rank", "cs_zscore"}:
        raise ValueError(
            f"Unknown trainer.target_transform={mode!r}; expected raw, cs_rank, or cs_zscore."
        )

    frame = pd.DataFrame(
        {"date": date_array, "target": target_array, "weight": weight_array}
    )
    eligible = frame["weight"].gt(0) & np.isfinite(frame["target"])
    transformed = pd.Series(0.0, index=frame.index, dtype=np.float64)
    grouped = frame.loc[eligible].groupby("date", sort=False)["target"]
    if normalized_mode == "cs_rank":
        transformed.loc[eligible] = (
            grouped.rank(pct=True, method="average").sub(0.5).mul(2.0)
        )
    else:
        mean = grouped.transform("mean")
        std = grouped.transform("std").where(lambda value: value > 1e-12, 1.0)
        transformed.loc[eligible] = (
            (frame.loc[eligible, "target"] - mean) / std
        ).clip(-3.0, 3.0)
    return transformed.to_numpy()


def _train_model(
    model: Any,
    x_train: np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    w_valid: np.ndarray,
    cfg: dict,
) -> Dict[str, Any]:
    family = cfg["model"]["family"].lower()
    log: Dict[str, Any] = {"model_family": family}

    if family == "xgboost":
        fit_kwargs: Dict[str, Any] = {
            "eval_set": [(x_valid, y_valid)],
            "verbose": False,
        }
        if w_train is not None:
            fit_kwargs["sample_weight"] = w_train
        if w_valid is not None:
            fit_kwargs["sample_weight_eval_set"] = [w_valid]
        model.fit(x_train, y_train, **fit_kwargs)
        log["best_iteration"] = getattr(model, "best_iteration", None)
        log["best_score"] = getattr(model, "best_score", None)
    elif family == "lightgbm":
        callbacks = []
        try:
            from lightgbm import early_stopping, log_evaluation

            early_rounds = cfg["model"].get("kwargs", {}).get("early_stopping_rounds", 10)
            callbacks.append(early_stopping(early_rounds))
            callbacks.append(log_evaluation(period=0))
        except ImportError:
            pass
        fit_kwargs = {"eval_set": [(x_valid, y_valid)], "callbacks": callbacks}
        if w_train is not None:
            fit_kwargs["sample_weight"] = w_train
        if w_valid is not None:
            fit_kwargs["eval_sample_weight"] = [w_valid]
        model.fit(x_train, y_train, **fit_kwargs)
        log["best_iteration"] = getattr(model, "best_iteration_", None)
        log["best_score"] = getattr(model, "best_score_", None)
    else:
        if w_train is not None:
            model.fit(x_train, y_train, sample_weight=w_train)
        else:
            model.fit(x_train, y_train)

    log["n_train"] = len(y_train)
    log["n_valid"] = len(y_valid)
    return log


def _predict(model: Any, features: np.ndarray) -> np.ndarray:
    return model.predict(features).ravel()


def run_backend(cfg: dict) -> Dict[str, Any]:
    """Run the full experiment using the ML backend."""
    trainer_cfg = cfg.get("trainer", {})
    target_transform = str(trainer_cfg.get("target_transform", "raw")).lower()
    outdir = trainer_cfg.get("outdir", cfg.get("outdir", "output"))
    os.makedirs(outdir, exist_ok=True)

    dataset = load_tabular_dataset(cfg)
    dates = dataset.X.index.get_level_values("date").values
    stocks = dataset.X.index.get_level_values("stock_code").values
    x_np = dataset.X.values
    y_np = dataset.y.values
    w_np = dataset.w.values

    all_logs: List[Dict[str, Any]] = []

    for split_idx, split_cfg in enumerate(cfg["dataset"]["splits"], start=1):
        split_name = f"split_{split_idx}"
        logger.info("===== %s =====", split_name)
        views = split_label_views(dataset.y, dataset.w, dataset.available_on, split_cfg, cfg["dataset"])
        train_mask = views["train"].eligible_mask
        valid_mask = views["valid"].eligible_mask

        x_train, y_train, w_train = x_np[train_mask], y_np[train_mask], w_np[train_mask]
        x_valid, y_valid, w_valid = x_np[valid_mask], y_np[valid_mask], w_np[valid_mask]
        y_train_fit = transform_training_target(
            y_train, w_train, dates[train_mask], target_transform
        )
        y_valid_fit = (
            y_valid
            if target_transform == "raw"
            else transform_training_target(
                y_valid, w_valid, dates[valid_mask], target_transform
            )
        )

        model = build_model(cfg)
        start_time = time.time()
        log = _train_model(
            model,
            x_train,
            y_train_fit,
            w_train,
            x_valid,
            y_valid_fit,
            w_valid,
            cfg,
        )
        log["train_time_sec"] = round(time.time() - start_time, 2)
        log["split"] = split_name
        log["target_transform"] = target_transform
        log["label_boundary"] = {name: view.audit for name, view in views.items()}

        split_dir = os.path.join(outdir, "fit", split_name)
        for name, view in views.items():
            mask = view.row_mask
            prediction = _predict(model, x_np[mask])
            labels, weights = view.y.to_numpy(), view.w.to_numpy()
            save_predictions(labels, prediction, weights, dates[mask], stocks[mask], os.path.join(split_dir, name))
            log[f"{name}_metrics"] = compute_metrics(labels, prediction, weights, dates[mask], stocks[mask])

        all_logs.append(log)

    return {"outdir": outdir, "split_logs": all_logs}
