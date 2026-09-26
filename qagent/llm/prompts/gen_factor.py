
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from qagent.llm.client import get_llm_response


SYSTEM_MESSAGE = """You design executable point-in-time equity alpha factors. Return JSON only."""


PIT_UNIVERSE_MESSAGE = """Point-in-time universe:
- This is a sparse daily-universe panel. Rows present on a date are exactly the eligible securities for that date.
- An absent `(date, stock_code)` row means the security is outside that day's universe; never recreate it by reindexing, pivoting to a global asset list, forward/backward filling across membership gaps, or joining an external universe.
- Cross-sectional ranks and normalizations must use only rows present on the same date.
- `{entity_id}` is a stable security identifier; do not interpret it as a ticker or numeric feature."""


USER_MESSAGE = """
Use the intervention idea as guidance and explore a diverse set of feasible alpha factors.
Generate at least {min_factors} and no more than {max_factors} factors.

Data and timing:
- `df` has sorted MultiIndex `(date, stock_code)` and columns {available_columns}.
- `market_*` is the market ETF value broadcast across stocks on each date.
- The model already uses factor[t-{factor_label_lag}] for label[t]; do not add a generic safety shift.

Hard constraints:
- Use only `df` and listed columns. No imports, labels/targets, weights, files, network, fitting, or dynamic execution.
- Temporal operations must be per stock and use current/past data only. No negative shift/diff,
  centered or reverse windows, backward fill, interpolation, or full-history temporal statistics.
- Cross-sectional transforms must group by date. Never use date-grouped `pct_change`.
- Return one finite numeric Series with exactly `df.index`; preserve index order and use explicit
  positive rolling windows and `min_periods`. Keep NaNs below 70%.
- Prefer vectorized grouped operations; avoid row/date/stock loops and `groupby.apply` when `transform` works.

Validator-safe patterns:
`ret = df["close"].groupby(level=1).transform(lambda s: s.pct_change(periods=5, fill_method=None))`
`avg = df["volume"].groupby(level=1).transform(lambda s: s.rolling(window=20, min_periods=10).mean())`
`rank = signal.groupby(level=0).rank(pct=True)`

Exploration policy:
- Preserve the plan's economic mechanism, but treat its exact construction as a seed rather than a rigid specification.
- Never invent unavailable data. A feasible OHLCV/market proxy is allowed only when its relationship
  to the mechanism is stated in `idea`; otherwise explore a nearby test of the same mechanism.
- Explore diverse but relevant constructions: direct implementations, alternate horizons, robust
  normalizations, economically motivated interactions, market-relative forms, and cross-sectional ranks.
- Diversity must come from a meaningful change in mechanism, horizon, inputs, interaction, or normalization;
  do not satisfy the minimum by renaming or trivially rescaling the same signal.
- Do not propose regression, PCA, or residualization that requires fitting, imports, or per-date loops.
- Prefer several useful variants over one over-specified factor, but do not add renamed duplicates or unrelated filler.
- Each `idea` must identify the variant's role, inputs, horizon, and expected complementarity.

Existing factors to avoid duplicating:
{factor_summary}

Intervention seed:
{proposed_improvement_ideas}

Return strict JSON with {min_factors} to {max_factors} top-level entries:
{
  "factor_name": {{
    "idea": "variant role, mechanism, inputs, horizon, and complementarity",
    "func": "def compute(df: pd.DataFrame) -> pd.Series:\\n    ..."
  }
}
No markdown or text outside the JSON object.
"""


def compact_factor_catalog(
    factor_summary: Any,
    *,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    if not isinstance(factor_summary, list):
        return []
    compact: List[Dict[str, Any]] = []
    for factor in factor_summary:
        if not isinstance(factor, dict):
            continue
        item: Dict[str, Any] = {
            key: factor.get(key)
            for key in ("name", "idea", "ic", "cluster_id", "factor_sign")
            if factor.get(key) is not None
        }
        if isinstance(item.get("idea"), str) and len(item["idea"]) > 160:
            item["idea"] = item["idea"][:157].rstrip() + "..."
        if item:
            compact.append(item)
    if len(compact) <= limit:
        return compact

    def strength(item: Dict[str, Any]) -> float:
        try:
            return abs(float(item.get("ic", 0.0)))
        except (TypeError, ValueError):
            return 0.0

    recent_count = min(5, limit)
    strongest = sorted(compact, key=strength, reverse=True)[: limit - recent_count]
    selected_names = {str(item.get("name")) for item in strongest}
    recent = [
        item
        for item in reversed(compact)
        if str(item.get("name")) not in selected_names
    ][:recent_count]
    return strongest + list(reversed(recent))


def _normalise_columns(columns: Optional[Iterable[Any]]) -> List[str]:
    if columns is None:
        return [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "market_open",
            "market_high",
            "market_low",
            "market_close",
            "market_volume",
        ]
    return [str(column) for column in columns]


def _valid_factor_payload(response: Any) -> bool:
    if not isinstance(response, dict) or not response:
        return False
    for name, payload in response.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(payload, dict):
            return False
        if not isinstance(payload.get("idea"), str) or not payload["idea"].strip():
            return False
        source = payload.get("func")
        if not isinstance(source, str) or "def compute" not in source:
            return False
    return True


def gen_factor_dict(
    factor_summary,
    proposed_improvement_ideas,
    llm,
    min_factors: int = 1,
    max_factors: int = 5,
    *,
    available_columns: Optional[Iterable[Any]] = None,
    factor_label_lag: int = 1,
    universe_context: Optional[Dict[str, Any]] = None,
) -> Optional[dict]:
    if isinstance(min_factors, bool) or int(min_factors) <= 0:
        raise ValueError("min_factors must be a positive integer")
    if isinstance(max_factors, bool) or int(max_factors) <= 0:
        raise ValueError("max_factors must be a positive integer")
    min_factors = int(min_factors)
    max_factors = int(max_factors)
    if min_factors > max_factors:
        raise ValueError("min_factors cannot exceed max_factors")
    prompt_template = USER_MESSAGE
    if isinstance(universe_context, dict) and universe_context.get("mode") == "point_in_time":
        pit_message = PIT_UNIVERSE_MESSAGE.replace(
            "{entity_id}", str(universe_context.get("entity_id") or "stock_code")
        )
        prompt_template = prompt_template.replace(
            "Hard constraints:",
            f"{pit_message}\n\nHard constraints:",
        )
    prompt = (
        prompt_template.replace("{factor_summary}", json.dumps(
            compact_factor_catalog(factor_summary),
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ))
        .replace(
            "{proposed_improvement_ideas}",
            proposed_improvement_ideas
            if isinstance(proposed_improvement_ideas, str)
            else json.dumps(
                proposed_improvement_ideas,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
        )
        .replace(
            "{available_columns}",
            json.dumps(_normalise_columns(available_columns), ensure_ascii=False),
        )
        .replace("{factor_label_lag}", str(int(factor_label_lag)))
        .replace("{min_factors}", str(min_factors))
        .replace("{max_factors}", str(max_factors))
    )
    response = get_llm_response(
        prompt,
        SYSTEM_MESSAGE,
        llm,
        max_retries=2,
    )
    if not _valid_factor_payload(response):
        return None


    return dict(list(response.items())[:max_factors])


__all__ = ["compact_factor_catalog", "gen_factor_dict"]
