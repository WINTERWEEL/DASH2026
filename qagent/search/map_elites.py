









from __future__ import annotations
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class StateEntry:
    state_id: str
    cell: Tuple[int, ...]
    strength_score: float
    diversity_score: float
    fitness_score: float
    generalization_score: float
    robustness_score: float
    purity_score: float
    fit_dir: str = ""


class MAPElite:
    def __init__(
        self,
        strength_edges: Optional[List[float]] = None,
        diversity_edges: Optional[List[float]] = None,
        strength_threshold: float = 0.03,
        diversity_threshold: float = -0.90,
        w_strength: float = 0.8,
        w_diversity: float = 0.2,
        load_yhat_fn: Optional[Callable[[str], pd.DataFrame]] = None,
        yhat_splits: Tuple[int, ...] = (1, 2, 3),
        bin_mode: str = "strength_diversity",
        generalization_edges: Optional[List[float]] = None,
        purity_edges: Optional[List[float]] = None,
        robustness_edges: Optional[List[float]] = None,
    ):
        self.strength_edges = strength_edges or [0.03]
        self.diversity_edges = diversity_edges or [-0.80]
        self.bin_mode = bin_mode
        self.generalization_edges = generalization_edges
        self.purity_edges = purity_edges
        self.robustness_edges = robustness_edges
        self._validate_bins()
        self.strength_threshold = strength_threshold
        self.diversity_threshold = diversity_threshold
        self.w_strength = w_strength
        self.w_diversity = w_diversity
        self._load_yhat_fn = load_yhat_fn
        self._yhat_splits = yhat_splits
        self._archive: Dict[Tuple[int, ...], List[StateEntry]] = {}
        self._all_states: Dict[str, StateEntry] = {}
        self._pair_cor: Dict[Tuple[str, str], float] = {}
        self._max_abs_cor: Dict[str, float] = {}

    def _load_preds(self, fit_dir: str) -> Dict[int, pd.Series]:

        if self._load_yhat_fn is not None:
            yhat_df = self._load_yhat_fn(fit_dir)
        else:
            yhat_df = self._default_load_yhat(fit_dir)
        return self._prepare_predictions(yhat_df)

    def _default_load_yhat(self, fit_dir: str) -> pd.DataFrame:
        frames = []
        for sid in self._yhat_splits:
            split_dir = os.path.join(fit_dir, f"split_{sid}")
            if not os.path.isdir(split_dir):
                continue
            for subset_name in ("train", "valid"):
                subset_dir = os.path.join(split_dir, subset_name)
                if not os.path.isdir(subset_dir):
                    continue
                for fname in sorted(os.listdir(subset_dir)):
                    if not fname.endswith(".csv"):
                        continue
                    df = pd.read_csv(os.path.join(subset_dir, fname))
                    if "Unnamed: 0" in df.columns:
                        df = df.drop(columns=["Unnamed: 0"])
                    rename = {}
                    if "ticker" in df.columns and "stock_code" not in df.columns:
                        rename["ticker"] = "stock_code"
                    if "pred" in df.columns and "yhat" not in df.columns:
                        rename["pred"] = "yhat"
                    if rename:
                        df = df.rename(columns=rename)
                    frames.append(df)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def add(self, state_id: str, scores: Dict[str, float], fit_dir: str) -> bool:





        if state_id in self._all_states:
            return False
        strength = scores["alpha_strength_score"]
        purity = scores["alpha_purity_score"]
        robustness = scores["alpha_robustness_score"]
        generalization = scores["alpha_generalization_score"]

        if strength < self.strength_threshold:
            logger.debug("State %s rejected: strength %.4f < %.4f", state_id, strength, self.strength_threshold)
            return False

        new_preds = self._load_preds(fit_dir)
        if not new_preds:
            logger.debug("State %s rejected: no prediction data in %s", state_id, fit_dir)
            return False

        cors_with_existing: Dict[str, float] = {}
        for eid, entry in self._all_states.items():
            existing_preds = self._load_preds(entry.fit_dir)
            cor = self._compute_mean_daily_cor(new_preds, existing_preds)
            self._pair_cor[tuple(sorted([state_id, eid]))] = cor
            cors_with_existing[eid] = cor
        del new_preds

        if cors_with_existing:
            max_abs = max(abs(c) for c in cors_with_existing.values())
            diversity_score = -max_abs
        else:
            max_abs = 0.0
            diversity_score = 0.0

        admitted = False
        if diversity_score > self.diversity_threshold:
            admitted = True
        else:
            most_similar_id = max(cors_with_existing, key=lambda k: abs(cors_with_existing[k]))
            if strength > self._all_states[most_similar_id].strength_score:
                admitted = True

        if not admitted:
            for k in list(self._pair_cor):
                if state_id in k:
                    del self._pair_cor[k]
            return False

        cell = self._compute_cell(strength, diversity_score, generalization, purity, robustness)
        fitness = self._fitness(strength, diversity_score)
        entry = StateEntry(
            state_id=state_id, cell=cell,
            strength_score=strength, diversity_score=diversity_score,
            fitness_score=fitness, generalization_score=generalization,
            robustness_score=robustness, purity_score=purity,
            fit_dir=fit_dir,
        )
        self._all_states[state_id] = entry
        self._max_abs_cor[state_id] = max_abs
        self._archive.setdefault(cell, []).append(entry)
        self._update_diversity_scores_after_add(state_id, cors_with_existing)
        logger.info("State %s -> cell %s  str=%.4f div=%.4f fit=%.4f", state_id, cell, strength, diversity_score, fitness)
        return True

    def sample(
        self,
        k: int,
        temperature: float = 1.0,
        sample_frontier_k: Optional[int] = None,
        sample_with_probability: bool = True,
    ) -> List[StateEntry]:













        if not self._archive:
            return []
        result: List[StateEntry] = []

        def score_key(entry: StateEntry) -> Tuple[float, float, float, str]:
            return (
                entry.fitness_score,
                entry.strength_score,
                entry.diversity_score,
                entry.state_id,
            )

        cells = list(self._archive.keys())
        if sample_with_probability:
            np.random.shuffle(cells)
        else:
            cells = sorted(cells)

        for cell in cells:
            entries = self._archive[cell]
            if not entries:
                continue
            n_pick = min(k, len(entries))
            if n_pick <= 0:
                continue
            if sample_with_probability:
                scores = np.array([e.fitness_score for e in entries])
                logits = (scores - scores.max()) / max(temperature, 1e-9)
                probs = np.exp(logits)
                probs = probs / probs.sum()
                chosen = np.random.choice(
                    len(entries), size=n_pick, replace=False, p=probs,
                )
                result.extend(entries[i] for i in chosen)
            else:
                ranked_entries = sorted(
                    entries,
                    key=score_key,
                    reverse=True,
                )
                result.extend(ranked_entries[:n_pick])

        if (
            sample_frontier_k is not None
            and sample_frontier_k > 0
            and len(result) > sample_frontier_k
        ):
            if sample_with_probability:
                pick_idx = np.random.choice(
                    len(result), size=sample_frontier_k, replace=False,
                )
                result = [result[i] for i in pick_idx]
            else:
                result = sorted(
                    result,
                    key=score_key,
                    reverse=True,
                )[:sample_frontier_k]

        return result

    def get_elite(
        self,
        k: int,
        score_type: str = "fitness",
    ) -> List[StateEntry]:

        attr_map = {
            "fitness": "fitness_score",
            "strength": "strength_score",
            "diversity": "diversity_score",
        }
        attr = attr_map.get(score_type)
        if attr is None:
            raise ValueError(
                f"Unknown score_type '{score_type}', "
                f"choose from {list(attr_map)}"
            )
        elites = list(self._all_states.values())
        return sorted(
            elites,
            key=lambda e: (
                getattr(e, attr),
                e.strength_score,
                e.diversity_score,
                e.state_id,
            ),
            reverse=True,
        )[: max(0, int(k))]

    @property
    def size(self) -> int:
        return len(self._all_states)

    @staticmethod
    def _entry_to_dict(e: StateEntry) -> Dict[str, Any]:

        return {
            "state_id": e.state_id,
            "cell": list(e.cell),
            "strength_score": e.strength_score,
            "diversity_score": e.diversity_score,
            "fitness_score": e.fitness_score,
            "generalization_score": e.generalization_score,
            "robustness_score": e.robustness_score,
            "purity_score": e.purity_score,
            "fit_dir": e.fit_dir,
        }

    def snapshot(self) -> Dict[str, Any]:




        cells_out: List[Dict[str, Any]] = []
        for cell in sorted(self._archive.keys()):
            entries = self._archive[cell]
            cells_out.append(
                {
                    "cell": list(cell),
                    "num_states": len(entries),
                    "states": [self._entry_to_dict(e) for e in entries],
                }
            )
        return {
            "archive_size": self.size,
            "num_occupied_cells": len(self._archive),
            "bin_mode": self.bin_mode,
            "behavior_dimensions": self.behavior_dimensions,
            "generalization_edges": self.generalization_edges,
            "purity_edges": self.purity_edges,
            "robustness_edges": self.robustness_edges,
            "strength_edges": list(self.strength_edges),
            "diversity_edges": list(self.diversity_edges),
            "w_strength": self.w_strength,
            "w_diversity": self.w_diversity,
            "strength_threshold": self.strength_threshold,
            "diversity_threshold": self.diversity_threshold,
            "cells": cells_out,
            "all_states": {
                sid: self._entry_to_dict(e)
                for sid, e in sorted(self._all_states.items())
            },
        }

    def restore(self, snapshot: Dict[str, Any]) -> None:

        self.bin_mode = snapshot.get("bin_mode", "strength_diversity")
        for name in ("generalization", "purity", "robustness"):
            setattr(self, f"{name}_edges", snapshot.get(f"{name}_edges"))
        self.strength_edges = list(snapshot.get("strength_edges", self.strength_edges))
        self.diversity_edges = list(snapshot.get("diversity_edges", self.diversity_edges))
        self._validate_bins()
        self.w_strength = float(snapshot.get("w_strength", self.w_strength))
        self.w_diversity = float(snapshot.get("w_diversity", self.w_diversity))
        self.strength_threshold = float(snapshot.get("strength_threshold", self.strength_threshold))
        self.diversity_threshold = float(snapshot.get("diversity_threshold", self.diversity_threshold))

        self._archive = {}
        self._all_states = {}
        self._pair_cor = {}
        self._max_abs_cor = {}

        raw_states = snapshot.get("all_states") or {}
        if not isinstance(raw_states, dict):
            raw_states = {}

        for state_id, raw_entry in raw_states.items():
            if not isinstance(raw_entry, dict):
                continue
            entry = StateEntry(
                state_id=str(raw_entry.get("state_id") or state_id),
                cell=(),
                strength_score=float(raw_entry.get("strength_score", 0.0)),
                diversity_score=float(raw_entry.get("diversity_score", 0.0)),
                fitness_score=float(raw_entry.get("fitness_score", 0.0)),
                generalization_score=float(raw_entry.get("generalization_score", 0.0)),
                robustness_score=float(raw_entry.get("robustness_score", 0.0)),
                purity_score=float(raw_entry.get("purity_score", 0.0)),
                fit_dir=str(raw_entry.get("fit_dir", "")),
            )
            entry.cell = self._compute_cell(
                entry.strength_score,
                entry.diversity_score,
                entry.generalization_score, entry.purity_score, entry.robustness_score,
            )
            self._all_states[entry.state_id] = entry
            self._archive.setdefault(entry.cell, []).append(entry)
            self._max_abs_cor[entry.state_id] = max(0.0, -float(entry.diversity_score))

    def summary(self) -> str:
        lines = [f"MAPElite archive: {self.size} states, {len(self._archive)} occupied cells"]
        for cell in sorted(self._archive):
            entries = self._archive[cell]
            lines.append(f"  cell {cell}: {len(entries)} states  {[e.state_id for e in entries]}")
        return "\n".join(lines)

    @property
    def behavior_dimensions(self) -> List[str]:
        return (["generalization", "purity", "robustness"]
                if self.bin_mode == "diagnostic" else ["strength", "diversity"])

    def _validate_bins(self) -> None:
        if self.bin_mode not in {"strength_diversity", "diagnostic"}:
            raise ValueError(f"Unknown MAP bin mode: {self.bin_mode}")
        for name in self.behavior_dimensions:
            edges = getattr(self, f"{name}_edges")
            if edges is None:
                raise ValueError(f"{name}_edges must be explicitly set for {self.bin_mode} bins")
            if not all(np.isfinite(x) for x in edges) or any(a >= b for a, b in zip(edges, edges[1:])):
                raise ValueError(f"{name}_edges must be finite and strictly increasing")

    def _compute_cell(
        self, strength: float, diversity: float,
        generalization: Optional[float] = None, purity: Optional[float] = None,
        robustness: Optional[float] = None,
    ) -> Tuple[int, ...]:
        if self.bin_mode == "diagnostic":
            values = (generalization, purity, robustness)
            if any(v is None or not np.isfinite(v) for v in values):
                raise ValueError("Diagnostic bin scores must be finite")
            return tuple(self._digitize(value, getattr(self, f"{name}_edges"))
                         for name, value in zip(self.behavior_dimensions, values))
        return (
            self._digitize(strength, self.strength_edges),
            self._digitize(diversity, self.diversity_edges),
        )

    @staticmethod
    def _digitize(value: float, edges: List[float]) -> int:
        for i, e in enumerate(edges):
            if value < e:
                return i
        return len(edges)

    @staticmethod
    def _prepare_predictions(yhat_df: pd.DataFrame) -> Dict[int, pd.Series]:
        preds: Dict[int, pd.Series] = {}
        for date, group in yhat_df.groupby("date"):
            preds[date] = group.set_index("stock_code")["yhat"].astype(np.float32)
        return preds

    @staticmethod
    def _compute_mean_daily_cor(preds_a: Dict, preds_b: Dict, min_obs: int = 30) -> float:
        common = set(preds_a) & set(preds_b)
        cors = []
        for d in common:
            a, b = preds_a[d], preds_b[d]
            idx = a.index.intersection(b.index)
            if len(idx) < min_obs:
                continue
            c = a[idx].corr(b[idx])
            if np.isfinite(c):
                cors.append(c)
        return float(np.mean(cors)) if cors else 0.0

    def _fitness(self, strength: float, diversity: float) -> float:
        return self.w_strength * strength + self.w_diversity * diversity

    def _update_diversity_scores_after_add(self, new_id: str, cors_with_existing: Dict[str, float]):
        for eid, cor in cors_with_existing.items():
            abs_cor = abs(cor)
            if abs_cor > self._max_abs_cor.get(eid, 0.0):
                self._max_abs_cor[eid] = abs_cor
                entry = self._all_states[eid]
                old_cell = entry.cell
                entry.diversity_score = -abs_cor
                entry.fitness_score = self._fitness(entry.strength_score, entry.diversity_score)
                new_cell = self._compute_cell(
                    entry.strength_score,
                    entry.diversity_score,
                    entry.generalization_score, entry.purity_score, entry.robustness_score,
                )
                if new_cell != old_cell:
                    self._archive[old_cell].remove(entry)
                    if not self._archive[old_cell]:
                        del self._archive[old_cell]
                    entry.cell = new_cell
                    self._archive.setdefault(new_cell, []).append(entry)
