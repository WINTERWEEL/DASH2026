from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
OBSERVATION_SYSTEM_MESSAGE = """You are an expert quantitative researcher focused on alpha discovery and prediction-performance diagnosis.

Adopt a quantitative research mindset.

Act diagnostically rather than descriptively.
Interpret observed patterns mechanistically.
Distinguish structural signal from noise.
Focus on abnormal, weak, unstable, or inconsistent patterns in the metric schema.
Do not propose fixes.
Do not speculate beyond the evidence in the metrics.
"""

OBSERVATION_USER_MESSAGE = """

Experiment Snapshot:
{experiment_snapshot}

{pit_universe_guidance}

Observation Metric View:
{metrics}

Previous Observations:
{previous_observations}

Prior Attempts on Current State:
{prior_reasoning_history}

Metric Context:
  The Experiment Snapshot is the authoritative description of the current candidate.
  `features.base_inputs` are the base columns available to the current experiment.
  `features.generated_factor_count = 0` means that no generated factors are tracked; it does NOT mean that the model has no input features.
  The Observation Metric View is a deterministic diagnostic subset of the full metric schema.
  Metrics not shown in this view may still exist and can be queried during later evidence planning.
  The view preserves the full schema hierarchy, so each scalar's exact `metric_path` is
  the dot-separated sequence of keys leading to that value.
  It includes summary scores, cross-split summaries, per-split core metrics,
  generalization gaps, and validation diagnostics.

Some specific metric definitions:
  - ic_mean: average Pearson cross-sectional correlation between prediction and realized return.
  - rankic_mean: average Spearman rank correlation between prediction and realized return.
  - icir / rankicir: mean divided by standard deviation across days. Higher means the signal is more consistent, not just stronger on average.
  - spread_mean: average return spread between the top-scored group and bottom-scored group. Higher is better.
  - spread_pos_rate: fraction of days with positive spread. Higher means the long-short ordering works more consistently.
  - beta_exposure: correlation between the daily cross-sectional mean of predictions and market return. Large absolute value suggests unwanted market-direction dependence.
  - rolling_rankic_std / rolling_ic_std / rolling_spread_std: rolling variability of the corresponding daily metrics. Higher means weaker temporal stability.
  - daily_mean_of_cross_sectional_std: average daily dispersion of predictions across stocks. Very small values can indicate weak cross-sectional differentiation.
  - daily_mean_of_cross_sectional_skew: average skewness of the daily prediction distribution. Large magnitude means predictions are persistently asymmetric.
  - daily_mean_of_cross_sectional_kurtosis: average tail-heaviness of the daily prediction distribution. High values indicate heavy tails or concentration in extremes.
  - daily_mean_of_cross_sectional_positive_ratio: average fraction of stocks with positive predictions each day. Values persistently far from 0.5 may indicate directional bias.
  - rankic_highlowvol_gap / spread_highlowvol_gap / ic_highlowvol_gap: performance difference between high-volatility and low-volatility regimes. Large magnitude implies strong volatility regime dependence.
  - rankic_updown_gap / spread_updown_gap / ic_updown_gap: performance difference between up-market and down-market regimes. Large magnitude implies directional market regime dependence.
  - *_rel_gap or *_rel_gap_diff: relative train-valid degradation. Positive values usually mean validation is worse than training.

Tasks:
  Identify abnormal or weak patterns from the Observation Metric View.

What counts as an abnormal pattern:
  - weak validation performance
  - large train-valid degradation
  - instability across time or across splits
  - strong regime dependence
  - suspicious distribution shape
  - poor robustness or poor consistency
  - any pattern suggesting the model is fragile, noisy, overfit, or not generalizing well

Instructions:
  - Synthesize {n_observations} distinct abnormal patterns.
  - Prioritize patterns that are supported by multiple metrics or repeated across splits.
  - You may include split-specific abnormalities if they are important.
  - Use Prior Attempts on Current State to avoid repeating or paraphrasing past observations.
  - Prefer materially different metric-supported abnormalities from prior reasoning.
  - If a past pattern must be revisited, use different evidence or a narrower scope and state a genuinely distinct abnormality.
  - Prior hypothesis verdicts and `outcome.status` are context for novelty only; derive every new observation from the current metric view.
  - Each observation must describe WHAT is abnormal, not WHY.
  - Each observation must be concise but specific.
  - For each pattern, provide:
      - pattern: a concise description of the abnormal pattern
      - severity: one of ["low", "medium", "high"]
      - scope: one of ["across_split", "split_specific", "regime_specific", "global"]
      - category: one or more of ["distributional", "stability", "alpha_strength", "generalization", "alpha_purity"]
      - evidence: a list of 1-3 structured references to exact scalar values in Metric Schema
  - Every evidence item must copy an exact `metric_path` from the Observation Metric View.
  - Copy the scalar at that path into `value`; the application will verify it locally.
  - Use `interpretation` only to explain what that value shows.
  - Avoid vague statements like:
      "The model is bad."
      "Some metrics are low."
      "There may be overfitting."

Output Format (Strict):
Return a JSON list of objects with the following structure (no markdown/code fences):

[
  {
    "pattern": "<WHAT is abnormal>",
    "severity": "high",
    "scope": "across_split",
    "category": ["generalization"],
    "evidence": [
      {
        "metric_path": "splits.split_1.valid.alpha_strength.rankic_mean",
        "value": 0.01,
        "interpretation": "Validation RankIC is weak in split 1."
      }
    ]
  }
]
"""




def prompt_observation(
    basic_metrics: dict,
    previous_observations: list,
    experiment_snapshot: dict,
    n_observations: int = 5,
    prior_reasoning_history: dict | None = None,
) -> str:
    universe = experiment_snapshot.get("universe") if isinstance(experiment_snapshot, dict) else None
    pit_universe_guidance = ""
    if isinstance(universe, dict) and universe.get("mode") == "point_in_time":
        pit_universe_guidance = (
            "PIT Universe Interpretation:\n"
            "  The sparse rows are the intended dated universe. An absent security is outside "
            "that date's universe, not automatically a missing-data anomaly."
        )
    return (
        OBSERVATION_USER_MESSAGE
        .replace(
            "{experiment_snapshot}",
            json.dumps(experiment_snapshot, ensure_ascii=False, indent=2, default=str),
        )
        .replace("{pit_universe_guidance}", pit_universe_guidance)
        .replace("{metrics}", json.dumps(basic_metrics, ensure_ascii=False, indent=2, default=str))
        .replace("{previous_observations}", json.dumps(previous_observations, ensure_ascii=False, indent=2, default=str))
        .replace(
            "{prior_reasoning_history}",
            json.dumps(prior_reasoning_history or {}, ensure_ascii=False, indent=2, default=str),
        )
        .replace("{n_observations}", str(n_observations))
    )


def gen_observation(
    basic_metrics: dict,
    previous_observations: list,
    llm,
    experiment_snapshot: dict,
    n_observations: int = 5,
    prior_reasoning_history: dict | None = None,
) -> list:
    from qagent.llm.client import get_llm_response

    prompt = prompt_observation(
        basic_metrics,
        previous_observations,
        experiment_snapshot=experiment_snapshot,
        n_observations=n_observations,
        prior_reasoning_history=prior_reasoning_history,
    )
    response = get_llm_response(prompt, OBSERVATION_SYSTEM_MESSAGE, llm)
    if isinstance(response, list):
        return response
    else:
        return None
