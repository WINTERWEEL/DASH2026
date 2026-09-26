from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd

METRIC_SCHEMA_SIGNIFICANT_DIGITS = 5


def round_metric_value(value: Any) -> Optional[float]:

    if not isinstance(value, (float, np.floating, int, np.integer)) or isinstance(value, bool):
        raise TypeError(f"Metric value must be numeric, got {type(value)}")
    numeric = float(value)
    if not np.isfinite(numeric):
        return None
    rounded = float(format(numeric, f".{METRIC_SCHEMA_SIGNIFICANT_DIGITS}g"))
    return 0.0 if rounded == 0 else rounded


def round_metric_schema(value: Any) -> Any:

    if isinstance(value, dict):
        return {key: round_metric_schema(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_metric_schema(item) for item in value]
    if isinstance(value, tuple):
        return tuple(round_metric_schema(item) for item in value)
    if isinstance(value, (float, np.floating)):
        return round_metric_value(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


DATE_RANGE_TRAIN={
        "split_1": {
            "train_range": [20050101, 20141231],
            "valid_range": [20150101, 20161231],
        },
        "split_2": {
            "train_range": [20070101, 20161231],
            "valid_range": [20170105, 20181231],
        },
        "split_3": {
            "train_range": [20090101, 20181231],
            "valid_range": [20190105, 20221231],
        },
}

DATE_RANGE_TEST={
        "split_1": {
            "train_range": [20050101, 20141231],
            "valid_range": [20150101, 20161231],
        },
        "split_2": {
            "train_range": [20070101, 20161231],
            "valid_range": [20170105, 20181231],
        },
        "split_3": {
            "train_range": [20090101, 20181231],
            "valid_range": [20190105, 20221231],
        },
}



@dataclass
class MetricSchema:








































    data_dict: Dict[str, pd.DataFrame]
    date_range: Dict[str, Any]
    use_w: bool = True
    min_obs_per_day: int = 10
    top_frac: float = 0.1
    eps: float = 1e-12
    alpha_strength_weight: float = 1.0
    alpha_purity_weight: float = 1.0
    alpha_robustness_weight: float = 0.2
    alpha_generalization_weight: float = 0.05



    def compute(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "splits": {},
            "cross_split_summary": {},
            "global_scores": {}

        }

        for split_name, df in self.data_dict.items():
            if split_name not in self.date_range:
                raise ValueError(f"{split_name} not found in date_range.")

            train_range = self.date_range[split_name].get("train_range")
            valid_range = self.date_range[split_name].get("valid_range")

            if train_range is None or valid_range is None:
                raise ValueError(f"{split_name} must contain train_range and valid_range.")

            train_metrics = self._compute_set_metrics(df, train_range)
            valid_metrics = self._compute_set_metrics(df, valid_range)
            gap_metrics = self._compute_gap(train_metrics, valid_metrics)
            result["splits"][split_name] = {
                "date_range":self.date_range[split_name],
                "train": train_metrics,
                "valid": valid_metrics,
                "gap": gap_metrics,
            }

        result["cross_split_summary"] = self._compute_cross_split_summary(result["splits"])
        result["summary_scores_across_splits_for_validset"] = self._compute_global_scores(
            result["splits"], result["cross_split_summary"]
        )




        return round_metric_schema(result)




    def _compute_set_metrics(self, df: pd.DataFrame, drange: List[Any]) -> Dict[str, Any]:
        sdf = self._slice_df_by_range(df, drange)
        sdf = self._filter_valid_rows(sdf)

        daily = self._compute_daily_panel(sdf)
        market_daily = self._build_market_daily_features(sdf)

        if not daily.empty and not market_daily.empty:
            daily = daily.merge(market_daily, on="date", how="left")

        metrics = {
            "alpha_strength": self._compute_alpha_strength(daily),
            "alpha_purity": self._compute_alpha_purity(daily),
            "stability": self._compute_stability(daily),
            "yhat_distribution": self._compute_distribution_health(daily),
            "regime_shift": self._compute_regime_shift(daily),
        }
        return metrics




    def _slice_df_by_range(self, df: pd.DataFrame, drange: List[Any]) -> pd.DataFrame:
        if not isinstance(df.index, pd.MultiIndex):
            raise ValueError("DataFrame index must be MultiIndex(date, stock_code).")
        if len(df.index.names) < 2:
            raise ValueError("MultiIndex must contain at least (date, stock_code).")

        date_values = df.index.get_level_values(0)
        stock_values = df.index.get_level_values(1)

        date_dt = pd.to_datetime(date_values.astype(str), format="%Y%m%d", errors="coerce")
        start_dt = pd.to_datetime(str(drange[0]), format="%Y%m%d", errors="coerce")
        end_dt = pd.to_datetime(str(drange[1]), format="%Y%m%d", errors="coerce")

        mask = (date_dt >= start_dt) & (date_dt <= end_dt)
        sdf = df.loc[mask].copy()

        if sdf.empty:
            return sdf

        new_date = date_dt[mask]
        sdf.index = pd.MultiIndex.from_arrays(
            [new_date, stock_values[mask]],
            names=[df.index.names[0], df.index.names[1]],
        )
        sdf = sdf.sort_index()
        return sdf

    def _filter_valid_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = ["y", "yhat", "market_close", "market_volume"]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

        sdf = df.copy()
        sdf = sdf[np.isfinite(sdf["y"]) & np.isfinite(sdf["yhat"])]

        if self.use_w:
            if "w" not in sdf.columns:
                raise ValueError("use_w=True but column 'w' not found.")
            sdf = sdf[sdf["w"] == 1]

        return sdf




    def _build_market_daily_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "date",
                    "market_close",
                    "market_volume",
                    "market_ret_1d",
                    "market_ret_5d",
                    "market_vol_20d",
                ]
            )

        tmp = df.reset_index()
        date_col = df.index.names[0]

        md = (
            tmp.groupby(date_col)[["market_close", "market_volume"]]
            .first()
            .reset_index()
            .rename(columns={date_col: "date"})
            .sort_values("date")
            .reset_index(drop=True)
        )

        md["market_ret_1d"] = md["market_close"].pct_change()
        md["market_ret_5d"] = md["market_close"].pct_change(5)
        md["market_vol_20d"] = md["market_ret_1d"].rolling(20, min_periods=5).std()

        return md




    def _compute_daily_panel(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        rows = []

        prev_pred: Optional[pd.Series] = None
        prev_rank: Optional[pd.Series] = None
        prev_top: Optional[set] = None
        prev_bottom: Optional[set] = None

        for date, g in df.groupby(level=0):
            g = g[["y", "yhat"]].dropna().copy()
            if len(g) < self.min_obs_per_day:
                continue

            y = g["y"].astype(float)
            p = g["yhat"].astype(float)
            n = len(g)

            ic = self._safe_corr(p, y, method="pearson")
            rankic = self._safe_corr(p, y, method="spearman")

            decile_info = self._compute_decile_metrics(g)
            dist_info = self._compute_cross_section_distribution(g)







































            rows.append(
                {
                    "date": date,
                    "n": n,
                    "ic": ic,
                    "rankic": rankic,
                    "spread": decile_info["spread"],
                    "top_return": decile_info["top_return"],
                    "bottom_return": decile_info["bottom_return"],

                    "daily_cs_mean": dist_info["daily_cs_mean"],
                    "daily_cs_std": dist_info["daily_cs_std"],
                    "daily_cs_skew": dist_info["daily_cs_skew"],
                    "daily_cs_kurtosis": dist_info["daily_cs_kurtosis"],
                    "daily_positive_ratio": dist_info["daily_positive_ratio"],






                }
            )






        if not rows:
            return pd.DataFrame()

        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)




    def _compute_alpha_strength(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return {
                "ic_mean": None,
                "ic_std": None,
                "icir": None,
                "ic_pos_rate": None,
                "rankic_mean": None,
                "rankic_std": None,
                "rankicir": None,
                "rankic_pos_rate": None,
                "spread_mean": None,
                "spread_std": None,

                "spread_pos_rate": None,

            }

        return {
            "ic_mean": self._nanmean(daily["ic"]),
            "ic_std": self._nanstd(daily["ic"]),
            "icir": self._ir(daily["ic"]),
            "ic_pos_rate": self._pos_rate(daily["ic"]),
            "rankic_mean": self._nanmean(daily["rankic"]),
            "rankic_std": self._nanstd(daily["rankic"]),
            "rankicir": self._ir(daily["rankic"]),
            "rankic_pos_rate": self._pos_rate(daily["rankic"]),
            "spread_mean": self._nanmean(daily["spread"]),
            "spread_std": self._nanstd(daily["spread"]),

            "spread_pos_rate": self._pos_rate(daily["spread"]),

        }

    def _compute_alpha_purity(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return {





                "beta_exposure": None,












            }



        daily_cs_mean_market_corr = self._safe_corr(daily["daily_cs_mean"], daily["market_ret_5d"], method="pearson")


















        return {
        "beta_exposure": daily_cs_mean_market_corr
        }

    def _compute_stability(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return {







                "rolling_rankic_std": None,
                "rolling_ic_std": None,
                "rolling_spread_std": None,
            }

        return {







            "rolling_rankic_std": self._rolling_std_of_mean(daily["rankic"], window=20),
            "rolling_ic_std": self._rolling_std_of_mean(daily["ic"], window=20),
            "rolling_spread_std": self._rolling_std_of_mean(daily["spread"], window=20),
        }

    def _compute_distribution_health(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return {
                "daily_mean_of_cross_sectional_mean": None,
                "daily_mean of_cross_sectional_std": None,
                "daily_std_of_cross_sectional_std": None,
                "daily_mean_of_cross_sectional_skew": None,
                "daily_mean_of_cross_sectional_kurtosis": None,
                "daily_mean_of_cross_sectional_positive_ratio": None,

            }

        return {
            "daily_mean_of_cross_sectional_mean": self._nanmean(daily["daily_cs_mean"]),
            "daily_mean_of_cross_sectional_std": self._nanmean(daily["daily_cs_std"]),
            "daily_std_of_cross_sectional_std": self._nanstd(daily["daily_cs_std"]),
            "daily_mean_of_cross_sectional_skew": self._nanmean(daily["daily_cs_skew"]),
            "daily_mean_of_cross_sectional_kurtosis": self._nanmean(daily["daily_cs_kurtosis"]),
            "daily_mean_of_cross_sectional_positive_ratio": self._nanmean(daily["daily_positive_ratio"]),

        }

    def _compute_regime_shift(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return {
                "by_regime": {
                    "high_vol": self._empty_regime_subset(),
                    "low_vol": self._empty_regime_subset(),
                    "up_market": self._empty_regime_subset(),
                    "down_market": self._empty_regime_subset(),
                },
                "regime_gap": {
                    "rankic_highlowvol_gap": None,
                    "spread_highlowvol_gap": None,

                    "ic_highlowvol_gap": None,
                    "rankic_updown_gap": None,
                    "spread_updown_gap": None,
                    "ic_updown_gap": None,

                },

            }

        by_regime = self._compute_by_regime(daily)
        regime_gap = self._compute_regime_gap(by_regime)


        return {
            "by_regime": by_regime,
            "regime_gap": regime_gap,

        }




    def _compute_by_regime(self, daily: pd.DataFrame) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        vol_cut = daily["market_vol_20d"].dropna().median()
        if pd.isna(vol_cut):
            high_vol = daily.iloc[0:0]
            low_vol = daily.iloc[0:0]
        else:
            high_vol = daily[daily["market_vol_20d"] >= vol_cut]
            low_vol = daily[daily["market_vol_20d"] < vol_cut]

        up_mkt = daily[daily["market_ret_5d"] >= 0]
        down_mkt = daily[daily["market_ret_5d"] < 0]

        out["high_vol"] = self._summarize_regime_subset(high_vol)
        out["low_vol"] = self._summarize_regime_subset(low_vol)
        out["up_market"] = self._summarize_regime_subset(up_mkt)
        out["down_market"] = self._summarize_regime_subset(down_mkt)
        return out

    def _summarize_regime_subset(self, df: pd.DataFrame) -> Dict[str, Any]:
        if df.empty:
            return self._empty_regime_subset()









        return {
            "rankic_mean": self._nanmean(df["rankic"]),
            "spread_mean": self._nanmean(df["spread"]),
            "ic_mean": self._nanmean(df["ic"]),


        }

    def _compute_regime_gap(self, by_regime: Dict[str, Any]) -> Dict[str, Any]:
        hv = by_regime["high_vol"]
        lv = by_regime["low_vol"]
        um = by_regime["up_market"]
        dm = by_regime["down_market"]

        return {
            "rankic_highlowvol_gap": self._safe_sub(hv["rankic_mean"], lv["rankic_mean"]),
            "spread_highlowvol_gap": self._safe_sub(hv["spread_mean"], lv["spread_mean"]),
            "ic_highlowvol_gap": self._safe_sub(hv["ic_mean"], lv["ic_mean"]),



            "rankic_updown_gap": self._safe_sub(um["rankic_mean"], dm["rankic_mean"]),
            "spread_updown_gap": self._safe_sub(um["spread_mean"], dm["spread_mean"]),
            "ic_updown_gap": self._safe_sub(um["ic_mean"], dm["ic_mean"]),



        }

    def _compute_temporal_drift(self, daily: pd.DataFrame) -> Dict[str, Any]:
        if daily.empty:
            return self._empty_temporal_drift()

        n = len(daily)
        one_third = max(n // 3, 1)

        early = daily.iloc[:one_third]
        middle = daily.iloc[one_third : 2 * one_third]
        late = daily.iloc[2 * one_third :]

        def _market_align(df_sub: pd.DataFrame) -> Optional[float]:
            tmp = df_sub[["spread", "market_ret_5d"]].dropna()
            if len(tmp) >= 3 and np.nanstd(tmp["market_ret_5d"].values) > self.eps:
                x = tmp["market_ret_5d"].values.astype(float)
                y = tmp["spread"].values.astype(float)
                return float(np.cov(x, y, ddof=0)[0, 1] / (np.var(x) + self.eps))
            return None

        rankic_early = self._nanmean(early["rankic"])
        rankic_middle = self._nanmean(middle["rankic"])
        rankic_late = self._nanmean(late["rankic"])

        spread_early = self._nanmean(early["spread"])
        spread_middle = self._nanmean(middle["spread"])
        spread_late = self._nanmean(late["spread"])





        cs_std_early = self._nanmean(early["daily_cs_std"])
        cs_std_late = self._nanmean(late["daily_cs_std"])

        return {
            "rankic_early": rankic_early,
            "rankic_middle": rankic_middle,
            "rankic_late": rankic_late,
            "spread_early": spread_early,
            "spread_middle": spread_middle,
            "spread_late": spread_late,



            "cs_std_early": cs_std_early,
            "cs_std_late": cs_std_late,
            "rankic_late_minus_early": self._safe_sub(rankic_late, rankic_early),
            "spread_late_minus_early": self._safe_sub(spread_late, spread_early),



            "cs_std_late_minus_early": self._safe_sub(cs_std_late, cs_std_early),
            "rolling_rankic_std": self._rolling_std_of_mean(daily["rankic"], window=20),

        }




    def _compute_gap(self, train_metrics: Dict[str, Any], valid_metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "alpha_gap": {
                "ic_rel_gap": self._relative_gap(
                    train_metrics["alpha_strength"]["ic_mean"],
                    valid_metrics["alpha_strength"]["ic_mean"],
                ),
                "rankic_rel_gap": self._relative_gap(
                    train_metrics["alpha_strength"]["rankic_mean"],
                    valid_metrics["alpha_strength"]["rankic_mean"],
                ),
                "spread_rel_gap": self._relative_gap(
                    train_metrics["alpha_strength"]["spread_mean"],
                    valid_metrics["alpha_strength"]["spread_mean"],
                ),
                "icir_rel_gap": self._relative_gap(
                    train_metrics["alpha_strength"]["icir"],
                    valid_metrics["alpha_strength"]["icir"],
                ),








            },
            "purity_gap": {




                "beta_exposure_rel_gap": self._relative_gap(
                    train_metrics["alpha_purity"]["beta_exposure"],
                    valid_metrics["alpha_purity"]["beta_exposure"],
                ),









            },
            "stability_gap": {












                "rolling_rankic_std_rel_gap": self._relative_gap(
                    train_metrics["stability"]["rolling_rankic_std"],
                    valid_metrics["stability"]["rolling_rankic_std"],
                ),
                "rolling_ic_std_rel_gap": self._relative_gap(
                    train_metrics["stability"]["rolling_ic_std"],
                    valid_metrics["stability"]["rolling_ic_std"],
                ),
            },
            "regime_gap": {
                "rankic_highlowvol_rel_gap_diff": self._relative_gap(
                    train_metrics["regime_shift"]["regime_gap"]["rankic_highlowvol_gap"],
                    valid_metrics["regime_shift"]["regime_gap"]["rankic_highlowvol_gap"],
                ),
                "ic_highlowvol_rel_gap_diff": self._relative_gap(
                    train_metrics["regime_shift"]["regime_gap"]["ic_highlowvol_gap"],
                    valid_metrics["regime_shift"]["regime_gap"]["ic_highlowvol_gap"],
                ),
                "spread_highlowvol_rel_gap_diff": self._relative_gap(
                    train_metrics["regime_shift"]["regime_gap"]["spread_highlowvol_gap"],
                    valid_metrics["regime_shift"]["regime_gap"]["spread_highlowvol_gap"],
                ),
                "rankic_updown_rel_gap_diff": self._relative_gap(
                    train_metrics["regime_shift"]["regime_gap"]["rankic_updown_gap"],
                    valid_metrics["regime_shift"]["regime_gap"]["rankic_updown_gap"],
                ),
                "ic_updown_rel_gap_diff": self._relative_gap(
                    train_metrics["regime_shift"]["regime_gap"]["ic_updown_gap"],
                    valid_metrics["regime_shift"]["regime_gap"]["ic_updown_gap"],
                ),








            },
        }




    def _compute_cross_split_summary(self, splits: Dict[str, Any]) -> Dict[str, Any]:
        valid_ic = []
        valid_rankic = []
        valid_spread = []
        valid_icir = []

        rankic_gap = []
        spread_gap = []
        icir_gap = []
        ic_gap = []
        rolling_rankic_std = []
        rolling_ic_std = []
        valid_beta_exposure = []
        valid_beta_exposure_abs = []
        for split_name, sm in splits.items():
            valid_icir.append(sm["valid"]["alpha_strength"]["icir"])
            valid_ic.append(sm["valid"]["alpha_strength"]["ic_mean"])
            valid_rankic.append(sm["valid"]["alpha_strength"]["rankic_mean"])
            valid_spread.append(sm["valid"]["alpha_strength"]["spread_mean"])

            ic_gap.append(sm["gap"]["alpha_gap"]["ic_rel_gap"])
            rankic_gap.append(sm["gap"]["alpha_gap"]["rankic_rel_gap"])
            spread_gap.append(sm["gap"]["alpha_gap"]["spread_rel_gap"])
            icir_gap.append(sm["gap"]["alpha_gap"]["icir_rel_gap"])
            beta_exposure = sm["valid"]["alpha_purity"]["beta_exposure"]
            valid_beta_exposure.append(beta_exposure)
            if beta_exposure is not None and np.isfinite(beta_exposure):
                valid_beta_exposure_abs.append(abs(float(beta_exposure)))
            rolling_rankic_std.append(sm["valid"]["stability"]["rolling_rankic_std"])
            rolling_ic_std.append(sm["valid"]["stability"]["rolling_ic_std"])


        return {
            "valid_alpha_summary": {
                "valid_ic_mean_across_splits": self._nanmean(valid_ic),
                "valid_ic_std_across_splits": self._nanstd(valid_ic),
                "valid_icir_mean_across_splits": self._nanmean(valid_icir),
                "valid_icir_std_across_splits": self._nanstd(valid_icir),
                "valid_rankic_mean_across_splits": self._nanmean(valid_rankic),
                "valid_rankic_std_across_splits": self._nanstd(valid_rankic),
                "valid_spread_mean_across_splits": self._nanmean(valid_spread),
                "valid_spread_std_across_splits": self._nanstd(valid_spread),
                "best_split_rankic": self._safe_max(valid_rankic),
                "worst_split_rankic_across_splits": self._safe_min(valid_rankic),
                "best_split_ic_across_splits": self._safe_max(valid_ic),
                "worst_split_ic_across_splits": self._safe_min(valid_ic),
                "best_split_icir_across_splits": self._safe_max(valid_icir),
                "worst_split_icir_across_splits": self._safe_min(valid_icir),
            },
            "valid_purity_summary": {


                "valid_beta_exposure_mean_across_splits": self._nanmean(valid_beta_exposure),
                "valid_beta_exposure_abs_mean_across_splits": self._nanmean(
                    valid_beta_exposure_abs
                ),
                "max_split_beta_exposure_across_splits": self._safe_max(valid_beta_exposure),
                "min_split_beta_exposure_across_splits": self._safe_min(valid_beta_exposure),



            },
            "generalization_summary": {
                "ic_gap_mean_across_splits": self._nanmean(ic_gap),
                "rankic_gap_mean_across_splits": self._nanmean(rankic_gap),
                "spread_gap_mean_across_splits": self._nanmean(spread_gap),
                "icir_gap_mean_across_splits": self._nanmean(icir_gap),


            },
            "robustness_summary": {
                "mean_of_rolling_rankic_std_across_splits": self._nanmean(rolling_rankic_std),
                "mean_of_rolling_ic_std_mean_across_splits": self._nanmean(rolling_ic_std),



            },
        }




    def _compute_global_scores(self, splits: Dict[str, Any], cross: Dict[str, Any]) -> Dict[str, Any]:
        rankic_mean = cross["valid_alpha_summary"]["valid_rankic_mean_across_splits"]
        ic_mean = cross["valid_alpha_summary"]["valid_ic_mean_across_splits"]
        icir_mean = cross["valid_alpha_summary"]["valid_icir_mean_across_splits"]
        valid_beta_exposure_abs_mean_across_splits = cross["valid_purity_summary"][
            "valid_beta_exposure_abs_mean_across_splits"
        ]
        valid_rolling_rankic_std_mean_across_splits = cross["robustness_summary"]["mean_of_rolling_rankic_std_across_splits"]
        valid_rolling_ic_std_mean_across_splits = cross["robustness_summary"]["mean_of_rolling_ic_std_mean_across_splits"]
        rankic_gap_mean_across_splits = cross["generalization_summary"]["rankic_gap_mean_across_splits"]
        icir_gap_mean_across_splits = cross["generalization_summary"]["icir_gap_mean_across_splits"]
        ic_gap_mean_across_splits = cross["generalization_summary"]["ic_gap_mean_across_splits"]
        alpha_strength_score = self._safe_sum(
            [
                rankic_mean,
                ic_mean,
            ]
        )

        alpha_purity_score = self._safe_sum(
            [
                self._safe_neg(valid_beta_exposure_abs_mean_across_splits),
            ]
        )

        alpha_robustness_score = self._safe_sum(
            [
                self._safe_neg(valid_rolling_rankic_std_mean_across_splits),
                self._safe_neg(valid_rolling_ic_std_mean_across_splits),
            ]
        )
        alpha_generalization_score = self._safe_sum(
            [
                self._safe_neg(rankic_gap_mean_across_splits),
                self._safe_neg(ic_gap_mean_across_splits),
                self._safe_neg(icir_gap_mean_across_splits),
            ]
        )

        return {
            "alpha_strength_score": alpha_strength_score,
            "alpha_purity_score": alpha_purity_score,
            "alpha_robustness_score": alpha_robustness_score,
            "alpha_generalization_score": alpha_generalization_score,
            "summary_score": self._safe_weighted_sum(
                [
                    (alpha_strength_score, self.alpha_strength_weight),
                    (alpha_purity_score, self.alpha_purity_weight),
                    (alpha_robustness_score, self.alpha_robustness_weight),
                    (alpha_generalization_score, self.alpha_generalization_weight),
                ]
            ),
        }

    def _generate_global_observations(self, splits: Dict[str, Any], cross: Dict[str, Any]) -> List[str]:
        obs: List[str] = []

        vr_mean = cross["valid_alpha_summary"]["valid_rankic_mean_across_splits"]
        vr_std = cross["valid_alpha_summary"]["valid_rankic_std_across_splits"]
        rg_mean = cross["generalization_summary"]["rankic_gap_mean_across_splits"]


        if vr_mean is not None:
            obs.append(f"Average valid RankIC across splits is {vr_mean:.5g}.")
        if vr_std is not None:
            obs.append(f"Cross-split dispersion of valid RankIC is {vr_std:.5g}.")
        if rg_mean is not None:
            obs.append(f"Average relative train-valid RankIC gap across splits is {rg_mean:.5g}.")







        return obs




    def _compute_decile_metrics(self, g: pd.DataFrame) -> Dict[str, float]:
        tmp = g.copy().sort_values("yhat")
        n = len(tmp)
        k = max(int(np.floor(n * self.top_frac)), 1)

        bottom = tmp.iloc[:k]
        top = tmp.iloc[-k:]

        top_return = float(top["y"].mean()) if len(top) else np.nan
        bottom_return = float(bottom["y"].mean()) if len(bottom) else np.nan
        spread = top_return - bottom_return if np.isfinite(top_return) and np.isfinite(bottom_return) else np.nan
















        return {
            "top_return": top_return,
            "bottom_return": bottom_return,
            "spread": spread,

        }

    def _compute_cross_section_distribution(self, g: pd.DataFrame) -> Dict[str, float]:
        p = g["yhat"].astype(float)
        abs_p = np.abs(p)

        return {
            "daily_cs_mean": float(np.mean(p)),
            "daily_cs_std": float(np.std(p, ddof=0)),
            "daily_cs_skew": self._series_skew(p),
            "daily_cs_kurtosis": self._series_kurtosis(p),
            "daily_positive_ratio": float(np.mean(p > 0)),

        }




    def _relative_gap(self, train_value: Optional[float], valid_value: Optional[float]) -> Optional[float]:
        if train_value is None or valid_value is None:
            return None
        if not np.isfinite(train_value) or not np.isfinite(valid_value):
            return None
        return float((train_value - valid_value) / (abs(train_value) + self.eps))

    def _safe_corr(self, a: pd.Series, b: pd.Series, method: str = "pearson") -> float:
        x = pd.Series(a).astype(float)
        y = pd.Series(b).astype(float)
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]
        y = y[m]
        if len(x) < 2:
            return np.nan
        if x.std(ddof=0) < self.eps or y.std(ddof=0) < self.eps:
            return np.nan
        try:
            return float(x.corr(y, method=method))
        except Exception:
            return np.nan

    def _get_top_bottom_sets(self, s: pd.Series, frac: float) -> Tuple[set, set]:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return set(), set()
        k = max(int(np.floor(n * frac)), 1)
        s_sorted = s.sort_values()
        bottom = set(s_sorted.iloc[:k].index.tolist())
        top = set(s_sorted.iloc[-k:].index.tolist())
        return top, bottom

    def _rolling_std_of_mean(self, s: pd.Series, window: int = 20) -> Optional[float]:
        if s is None or len(s) == 0:
            return None
        x = pd.Series(s).astype(float)
        if x.notna().sum() < max(3, window // 2):
            return self._nanstd(x)
        roll = x.rolling(window=window, min_periods=max(3, window // 2)).mean()
        return self._nanstd(roll)

    def _rolling_market_alignment_std(self, daily: pd.DataFrame, window: int = 20) -> Optional[float]:
        if daily.empty:
            return None

        vals = []
        for i in range(len(daily)):
            start = max(0, i - window + 1)
            sub = daily.iloc[start : i + 1]
            tmp = sub[["spread", "market_ret_5d"]].dropna()
            if len(tmp) < max(3, window // 3):
                vals.append(np.nan)
                continue

            x = tmp["market_ret_5d"].values.astype(float)
            y = tmp["spread"].values.astype(float)
            if np.nanstd(x) < self.eps:
                vals.append(np.nan)
            else:
                vals.append(float(np.cov(x, y, ddof=0)[0, 1] / (np.var(x) + self.eps)))

        return self._nanstd(vals)

    def _top_abs_mass_share(self, abs_s: pd.Series, frac: float = 0.05) -> float:
        x = pd.Series(abs_s).dropna().astype(float)
        if len(x) == 0:
            return np.nan
        k = max(int(np.floor(len(x) * frac)), 1)
        total = float(x.sum())
        if total < self.eps:
            return 0.0
        top_mass = float(x.sort_values(ascending=False).iloc[:k].sum())
        return top_mass / total

    def _series_skew(self, s: pd.Series) -> float:
        x = pd.Series(s).dropna().astype(float)
        if len(x) < 3:
            return np.nan
        return float(x.skew())

    def _series_kurtosis(self, s: pd.Series) -> float:
        x = pd.Series(s).dropna().astype(float)
        if len(x) < 4:
            return np.nan
        return float(x.kurtosis())

    def _nanmean(self, x) -> Optional[float]:
        arr = pd.Series(x).dropna().astype(float)
        if len(arr) == 0:
            return None
        return float(arr.mean())

    def _nanstd(self, x) -> Optional[float]:
        arr = pd.Series(x).dropna().astype(float)
        if len(arr) == 0:
            return None
        return float(arr.std(ddof=0))

    def _pos_rate(self, x) -> Optional[float]:
        arr = pd.Series(x).dropna().astype(float)
        if len(arr) == 0:
            return None
        return float(np.mean(arr > 0))

    def _ir(self, x) -> Optional[float]:
        mu = self._nanmean(x)
        sd = self._nanstd(x)
        if mu is None or sd is None or abs(sd) < self.eps:
            return None
        return float(mu / sd)

    def _safe_sub(self, a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None:
            return None
        if not np.isfinite(a) or not np.isfinite(b):
            return None
        return float(a - b)

    def _safe_sum(self, vals: List[Optional[float]]) -> Optional[float]:
        xs = [v for v in vals if v is not None and np.isfinite(v)]
        if not xs:
            return None
        return float(sum(xs))

    def _safe_weighted_sum(
        self, vals: List[tuple[Optional[float], Optional[float]]]
    ) -> Optional[float]:
        xs = [
            float(v) * float(w)
            for v, w in vals
            if v is not None and w is not None and np.isfinite(v) and np.isfinite(w)
        ]
        if not xs:
            return None
        return float(sum(xs))

    def _safe_neg(self, x: Optional[float]) -> Optional[float]:
        if x is None or not np.isfinite(x):
            return None
        return float(-x)

    def _safe_max(self, vals: List[Optional[float]]) -> Optional[float]:
        xs = [v for v in vals if v is not None and np.isfinite(v)]
        if not xs:
            return None
        return float(max(xs))

    def _safe_min(self, vals: List[Optional[float]]) -> Optional[float]:
        xs = [v for v in vals if v is not None and np.isfinite(v)]
        if not xs:
            return None
        return float(min(xs))

    def _get_worst_gap_split(self, splits: Dict[str, Any], gap_key: str) -> Optional[str]:
        worst_name = None
        worst_val = -np.inf
        for split_name, sm in splits.items():
            val = sm["gap"]["alpha_gap"].get(gap_key)
            if val is None or not np.isfinite(val):
                continue
            if val > worst_val:
                worst_val = val
                worst_name = split_name
        return worst_name

    def _empty_regime_subset(self) -> Dict[str, Any]:
        return {
            "rankic_mean": None,
            "spread_mean": None,
            "score_turnover": None,
            "market_alignment": None,
        }

    def _empty_temporal_drift(self) -> Dict[str, Any]:
        return {
            "rankic_early": None,
            "rankic_middle": None,
            "rankic_late": None,
            "spread_early": None,
            "spread_middle": None,
            "spread_late": None,
            "market_alignment_early": None,
            "market_alignment_middle": None,
            "market_alignment_late": None,
            "cs_std_early": None,
            "cs_std_late": None,
            "rankic_late_minus_early": None,
            "spread_late_minus_early": None,
            "market_alignment_late_minus_early": None,
            "cs_std_late_minus_early": None,
            "rolling_rankic_std": None,
            "rolling_market_alignment_std": None,
        }

def compute_delta(
    metric_schema_baseline: Dict[str, Any],
    metric_schema_new: Dict[str, Any],
) -> Dict[str, Any]:










    def _is_valid_number(x: Any) -> bool:
        if isinstance(x, bool):
            return False
        if not isinstance(x, (int, float, np.number)):
            return False
        return bool(np.isfinite(float(x)))

    def _delta_node(base_node: Any, new_node: Any) -> Optional[Any]:
        if isinstance(base_node, dict) and isinstance(new_node, dict):
            out: Dict[str, Any] = {}
            for k in new_node.keys():
                if k == "date_range":
                    continue
                if k not in base_node:
                    continue
                child = _delta_node(base_node[k], new_node[k])
                if child is not None:
                    out[k] = child
            return out if out else None

        if _is_valid_number(base_node) and _is_valid_number(new_node):
            return float(new_node) - float(base_node)

        return None

    delta = _delta_node(metric_schema_baseline, metric_schema_new)
    return round_metric_schema(delta) if isinstance(delta, dict) else {}
