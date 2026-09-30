"""Sklearn-compatible model builders, editable by model proposals.

Models must expose fit and predict; predictions contain one value per sample.
Keep data loading, split selection, and output handling outside this module.
"""
from __future__ import annotations

from typing import Any


def _build_xgboost(**kwargs):
    from xgboost import XGBRegressor

    early = kwargs.pop("early_stopping_rounds", None)
    model = XGBRegressor(**kwargs)
    if early is not None:
        model.set_params(early_stopping_rounds=early)
    return model


def _build_lightgbm(**kwargs):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(**kwargs)


def _build_ridge(**kwargs):
    from sklearn.linear_model import Ridge

    return Ridge(**kwargs)


def _build_linear(**kwargs):
    from sklearn.linear_model import LinearRegression

    return LinearRegression(**kwargs)


MODEL_REGISTRY = {
    "xgboost": _build_xgboost,
    "lightgbm": _build_lightgbm,
    "ridge": _build_ridge,
    "linear": _build_linear,
}


def build_model(cfg: dict) -> Any:
    """Instantiate the selected ML model."""
    model_cfg = cfg["model"]
    family = model_cfg["family"].lower()
    kwargs = dict(model_cfg.get("kwargs", {}))
    builder = MODEL_REGISTRY.get(family)
    if builder is None:
        raise ValueError(
            f"Unknown ML model family '{family}'. Available: {list(MODEL_REGISTRY.keys())}"
        )
    return builder(**kwargs)
