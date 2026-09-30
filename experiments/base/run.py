"""Unified entry point for ML and DL experiments.

Select the backend through configuration while preserving the shared dataset,
split, and prediction contracts. This runner is not editable by model proposals.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict

import yaml

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _load_yaml_dict(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _resolve_backend_runner(backend: str):
    if backend == "ml":
        from .backends.ml.trainer import run_backend

        return run_backend
    if backend == "dl":
        from .backends.dl.trainer import run_backend

        return run_backend
    raise ValueError(f"Unknown backend '{backend}'. Available: ['ml', 'dl']")


def run(cfg: dict) -> Dict[str, Any]:
    backend = cfg.get("backend", "ml").lower()
    logger.info("Running experiment with backend=%s model_family=%s", backend, cfg.get("model", {}).get("family"))
    result = _resolve_backend_runner(backend)(cfg)
    outdir = result["outdir"]
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "train_log.json")
    with open(log_path, "w") as f:
        json.dump(result["split_logs"], f, indent=2, default=str)
    logger.info("Train log saved to %s", log_path)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run unified experiment with ML or DL backend.")
    default_config = os.path.join(os.path.dirname(__file__), "config.yaml")
    parser.add_argument("--config", type=str, default=default_config)
    parser.add_argument("--outdir", type=str, default=None, help="Override trainer.outdir in config")
    args = parser.parse_args()

    cfg = _load_yaml_dict(args.config)
    if args.outdir is not None:
        cfg.setdefault("trainer", {})["outdir"] = args.outdir

    result = run(cfg)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
