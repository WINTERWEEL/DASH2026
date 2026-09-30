import numpy as np
import glob
import os
import re
from typing import Any, Dict, Optional, Tuple, Union
import pandas as pd
from dash.data.panel import read_prediction_csv


class ICEvaluator:
    def __init__(
        self,
        y_true: np.ndarray,
        y_hat: np.ndarray,
        w: np.ndarray,
        dates: Optional[np.ndarray] = None,
        stocks: Optional[np.ndarray] = None,
    ):
        assert y_true.shape == y_hat.shape == w.shape
        self.y_true = y_true
        self.y_hat = y_hat
        self.w = w
        self.T, self.N = y_true.shape
        self.dates = dates
        self.stocks = stocks
        self.ic_ts = self._compute_ic_ts()


    @staticmethod
    def _safe_corr(x, y):
        if len(x) < 5:
            return np.nan
        sx, sy = np.std(x), np.std(y)
        if sx == 0 or sy == 0:
            return np.nan
        return np.corrcoef(x, y)[0, 1]

    def _compute_ic_ts(self):
        ic = np.full(self.T, np.nan)
        for t in range(self.T):
            mask = (self.w[t] == 1)
            mask &= np.isfinite(self.y_true[t]) & np.isfinite(self.y_hat[t])
            if mask.sum() < 5:
                continue
            ic[t] = self._safe_corr(
                self.y_hat[t][mask],
                self.y_true[t][mask],
            )
        return ic


    def overall_metrics(self) -> Dict:
        valid = np.isfinite(self.ic_ts)
        ic = self.ic_ts[valid]
        if len(ic) < 10:
            return {}

        mean = ic.mean()
        std = ic.std()

        return {
            "mean_ic": mean,
            "std_ic": std,
            "ic_ir": mean / std if std > 0 else np.nan,
            "t_stat": mean / (std / np.sqrt(len(ic))),
            "positive_ratio": (ic > 0).mean(),
            "skew": self._skew(ic),
            "kurtosis": self._kurtosis(ic),
            "max_drawdown": self._ic_drawdown(ic),
        }


    def temporal_metrics(
        self,
        rolling_window: int = 20,
        regime_mask: Optional[np.ndarray] = None,
    ) -> Dict:

        ic = self.ic_ts
        valid = np.isfinite(ic)

        out = {
            "rolling_ic": self._rolling_mean(ic, rolling_window),
            "zero_crossing_rate": self._zero_crossing(ic),
            "half_life": self._half_life(ic),
            "persistence": self._persistence(ic),
        }

        if regime_mask is not None:
            out["regime_ic"] = self._regime_ic(ic, regime_mask)

        return out


    def cross_sectional_metrics(self) -> Dict:
        if self.w.size == 0:
            return {}
        return {
            "avg_coverage": self.w.mean(),
            "effective_n": self.w.sum(axis=1).mean(),
            "rank_ic": self._rank_ic(),
            "tail_ic": self._tail_ic(q=0.1),
            "bucket_ic": self._bucket_ic(num_bucket=5),
        }


    @staticmethod
    def _safe_ratio(num, denom):
        return num / denom if denom > 0 else np.nan

    def prediction_overall_metrics(self) -> Dict:


        mask = (self.w == 1) & np.isfinite(self.y_true) & np.isfinite(self.y_hat)
        n = int(mask.sum())
        if n < 5:
            return {}

        y = self.y_true[mask]
        yhat = self.y_hat[mask]
        err = yhat - y
        abs_err = np.abs(err)

        eps = 1e-12
        nonzero = np.abs(y) > eps
        smape = float(np.mean(2 * abs_err / (np.abs(y) + np.abs(yhat) + eps)))
        mape = float(np.mean(abs_err[nonzero] / np.abs(y[nonzero]))) if np.any(nonzero) else np.nan


        dir_mask = y != 0
        dir_acc = float(np.mean(np.sign(yhat[dir_mask]) == np.sign(y[dir_mask]))) if dir_mask.sum() > 0 else np.nan

        pred_up = yhat > 0
        pred_down = yhat < 0
        true_up = y > 0
        true_down = y < 0

        return {
            "sample_size": n,
            "mae": float(np.mean(abs_err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "median_abs_error": float(np.median(abs_err)),
            "mape": mape,
            "smape": smape,
            "bias": float(np.mean(err)),
            "directional_accuracy": dir_acc,
            "up_precision": self._safe_ratio(int(np.sum(pred_up & true_up)), int(np.sum(pred_up))),
            "down_precision": self._safe_ratio(int(np.sum(pred_down & true_down)), int(np.sum(pred_down))),
            "up_recall": self._safe_ratio(int(np.sum(pred_up & true_up)), int(np.sum(true_up))),
            "down_recall": self._safe_ratio(int(np.sum(pred_down & true_down)), int(np.sum(true_down))),
            "abs_error_p90": float(np.quantile(abs_err, 0.90)),
            "abs_error_p95": float(np.quantile(abs_err, 0.95)),
        }

    def prediction_temporal_metrics(self, rolling_window: int = 20, min_cs_n: int = 5) -> Dict:


        mae_ts = np.full(self.T, np.nan)
        rmse_ts = np.full(self.T, np.nan)
        bias_ts = np.full(self.T, np.nan)
        dir_acc_ts = np.full(self.T, np.nan)
        smape_ts = np.full(self.T, np.nan)
        valid_n_ts = np.zeros(self.T, dtype=int)
        coverage_ts = np.full(self.T, np.nan)

        eps = 1e-12
        for t in range(self.T):
            mask = (self.w[t] == 1) & np.isfinite(self.y_true[t]) & np.isfinite(self.y_hat[t])
            n = int(mask.sum())
            valid_n_ts[t] = n
            coverage_ts[t] = n / self.N if self.N > 0 else np.nan
            if n < min_cs_n:
                continue

            y = self.y_true[t][mask]
            yhat = self.y_hat[t][mask]
            err = yhat - y
            abs_err = np.abs(err)

            mae_ts[t] = np.mean(abs_err)
            rmse_ts[t] = np.sqrt(np.mean(err ** 2))
            bias_ts[t] = np.mean(err)

            dir_mask = y != 0
            if dir_mask.sum() > 0:
                dir_acc_ts[t] = np.mean(np.sign(yhat[dir_mask]) == np.sign(y[dir_mask]))

            smape_ts[t] = np.mean(2 * abs_err / (np.abs(y) + np.abs(yhat) + eps))

        return {
            "dates": self.dates.tolist() if self.dates is not None else None,
            "coverage_ts": coverage_ts,
            "valid_n_ts": valid_n_ts,
            "mae_ts": mae_ts,
            "rmse_ts": rmse_ts,
            "bias_ts": bias_ts,
            "directional_accuracy_ts": dir_acc_ts,
            "smape_ts": smape_ts,
            "rolling": {
                "mae": self._rolling_mean(mae_ts, rolling_window),
                "rmse": self._rolling_mean(rmse_ts, rolling_window),
                "bias": self._rolling_mean(bias_ts, rolling_window),
                "directional_accuracy": self._rolling_mean(dir_acc_ts, rolling_window),
                "smape": self._rolling_mean(smape_ts, rolling_window),
                "coverage": self._rolling_mean(coverage_ts, rolling_window),
            },
        }

    def prediction_cross_sectional_metrics(self, top_k: int = 10, min_time_n: int = 10) -> Dict:


        mae = np.full(self.N, np.nan)
        rmse = np.full(self.N, np.nan)
        bias = np.full(self.N, np.nan)
        dir_acc = np.full(self.N, np.nan)
        n_ts = np.zeros(self.N, dtype=int)

        eps = 1e-12
        for i in range(self.N):
            mask = (self.w[:, i] == 1) & np.isfinite(self.y_true[:, i]) & np.isfinite(self.y_hat[:, i])
            n = int(mask.sum())
            n_ts[i] = n
            if n < min_time_n:
                continue

            y = self.y_true[:, i][mask]
            yhat = self.y_hat[:, i][mask]
            err = yhat - y
            abs_err = np.abs(err)

            mae[i] = np.mean(abs_err)
            rmse[i] = np.sqrt(np.mean(err ** 2))
            bias[i] = np.mean(err)

            dir_mask = y != 0
            if dir_mask.sum() > 0:
                dir_acc[i] = np.mean(np.sign(yhat[dir_mask]) == np.sign(y[dir_mask]))

        stock_labels = (
            [str(s) for s in self.stocks.tolist()]
            if self.stocks is not None
            else [f"stock_{i}" for i in range(self.N)]
        )

        def _topk_by(arr, key_name: str, reverse: bool = True):
            idx = np.where(np.isfinite(arr))[0]
            if len(idx) == 0:
                return []
            order = idx[np.argsort(arr[idx])]
            if reverse:
                order = order[::-1]
            order = order[: max(0, int(top_k))]
            out = []
            for j in order:
                out.append(
                    {
                        "stock": stock_labels[j],
                        key_name: float(arr[j]),
                        "mae": float(mae[j]) if np.isfinite(mae[j]) else np.nan,
                        "rmse": float(rmse[j]) if np.isfinite(rmse[j]) else np.nan,
                        "bias": float(bias[j]) if np.isfinite(bias[j]) else np.nan,
                        "directional_accuracy": float(dir_acc[j]) if np.isfinite(dir_acc[j]) else np.nan,
                        "n": int(n_ts[j]),
                    }
                )
            return out

        valid_mae = mae[np.isfinite(mae)]
        valid_bias = bias[np.isfinite(bias)]
        valid_dir = dir_acc[np.isfinite(dir_acc)]

        return {
            "per_stock_summary": {
                "valid_stock_count": int(np.isfinite(mae).sum()),
                "mean_mae_across_stocks": float(np.mean(valid_mae)) if len(valid_mae) else np.nan,
                "median_mae_across_stocks": float(np.median(valid_mae)) if len(valid_mae) else np.nan,
                "p90_mae_across_stocks": float(np.quantile(valid_mae, 0.90)) if len(valid_mae) else np.nan,
                "mean_abs_bias_across_stocks": float(np.mean(np.abs(valid_bias))) if len(valid_bias) else np.nan,
                "median_directional_accuracy_across_stocks": float(np.median(valid_dir)) if len(valid_dir) else np.nan,
            },
            "top_worst_mae": _topk_by(mae, "mae", reverse=True),
            "top_abs_bias": _topk_by(np.abs(bias), "abs_bias", reverse=True),
            "top_worst_directional_accuracy": _topk_by(dir_acc, "directional_accuracy", reverse=False),
        }


    @staticmethod
    def _rolling_mean(x, window):
        out = np.full_like(x, np.nan)
        for t in range(window, len(x)):
            seg = x[t - window : t]
            seg = seg[np.isfinite(seg)]
            if len(seg) > window // 3:
                out[t] = seg.mean()
        return out

    @staticmethod
    def _zero_crossing(x):
        x = x[np.isfinite(x)]
        if len(x) < 5:
            return np.nan
        return np.mean(np.diff(np.sign(x)) != 0)

    @staticmethod
    def _half_life(x):
        x = x[np.isfinite(x)]
        if len(x) < 10:
            return np.nan
        ac = np.corrcoef(x[:-1], x[1:])[0, 1]
        if ac <= 0:
            return 0
        return -np.log(2) / np.log(ac)

    @staticmethod
    def _persistence(x):
        x = x[np.isfinite(x)]
        if len(x) < 5:
            return np.nan
        return np.mean(x[1:] * x[:-1] > 0)

    def _regime_ic(self, ic, mask):
        valid = np.isfinite(ic) & mask
        if valid.sum() < 10:
            return {}
        return {
            "mean": ic[valid].mean(),
            "ir": ic[valid].mean() / ic[valid].std(),
            "sample_size": int(valid.sum()),
        }

    def _rank_ic(self):
        from scipy.stats import spearmanr

        ic = []
        for t in range(self.T):
            mask = self.w[t] == 1
            if mask.sum() < 5:
                continue
            r, _ = spearmanr(
                self.y_hat[t][mask],
                self.y_true[t][mask],
            )
            ic.append(r)
        return np.nan if len(ic) == 0 else np.nanmean(ic)

    def _tail_ic(self, q=0.1):
        ic = []
        for t in range(self.T):
            mask = self.w[t] == 1
            if mask.sum() < 10:
                continue
            yhat = self.y_hat[t][mask]
            ytrue = self.y_true[t][mask]
            lo, hi = np.quantile(yhat, [q, 1 - q])
            tail = (yhat <= lo) | (yhat >= hi)
            if tail.sum() < 5:
                continue
            ic.append(self._safe_corr(yhat[tail], ytrue[tail]))
        return np.nan if len(ic) == 0 else np.nanmean(ic)

    def _bucket_ic(self, num_bucket=5):
        bucket_ics = []
        for t in range(self.T):
            mask = self.w[t] == 1
            if mask.sum() < num_bucket * 3:
                continue
            order = np.argsort(self.y_hat[t][mask])
            ytrue = self.y_true[t][mask][order]
            buckets = np.array_split(ytrue, num_bucket)
            bucket_ics.append([b.mean() for b in buckets])
        if len(bucket_ics) == 0:
            return np.nan
        return np.nanmean(bucket_ics, axis=0).tolist()


    @staticmethod
    def _skew(x):
        m, s = x.mean(), x.std()
        return np.mean(((x - m) / s) ** 3) if s > 0 else np.nan

    @staticmethod
    def _kurtosis(x):
        m, s = x.mean(), x.std()
        return np.mean(((x - m) / s) ** 4) if s > 0 else np.nan

    @staticmethod
    def _ic_drawdown(ic):
        if len(ic) == 0:
            return np.nan
        cum = np.cumsum(ic - np.mean(ic))
        peak = np.maximum.accumulate(cum)
        return np.max(peak - cum)


    def evaluate(
        self,
        rolling_window: int = 20,
        regime_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        return {
            "overall": self.overall_metrics(),
            "temporal": self.temporal_metrics(
                rolling_window, regime_mask
            ),
            "cross_sectional": self.cross_sectional_metrics(),
            "prediction": {
                "overall": self.prediction_overall_metrics(),
                "temporal": self.prediction_temporal_metrics(rolling_window=rolling_window),
                "cross_sectional": self.prediction_cross_sectional_metrics(),
            },
        }


def _parse_yyyymmdd_from_filename(path: str) -> Optional[int]:

    base = os.path.basename(path)
    m = re.search(r"(\d{8})", base)
    return int(m.group(1)) if m else None


def read_data(
    input_dir: str,
    start_date: Optional[Union[int, str]] = None,
    end_date: Optional[Union[int, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:


    if start_date is not None and end_date is None:
        raise ValueError("end_date must be provided when start_date is not None")
    if end_date is not None and start_date is None:
        raise ValueError("start_date must be provided when end_date is not None")

    start = int(start_date) if start_date is not None else None
    end = int(end_date) if end_date is not None else None

    all_files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    yhat_files = all_files
    if start is not None:
        yhat_files = [
            f
            for f in all_files
            if (d := _parse_yyyymmdd_from_filename(f)) is not None and start <= d <= end
        ]
        if not yhat_files:
            avail = sorted(
                d for f in all_files if (d := _parse_yyyymmdd_from_filename(f)) is not None
            )
            if avail:
                raise FileNotFoundError(
                    f"No yhat CSVs found in requested range [{start}, {end}] under {input_dir}. "
                    f"Available filename dates look like [{avail[0]}, {avail[-1]}]."
                )
            raise FileNotFoundError(
                f"No yhat CSVs found in requested range [{start}, {end}] under {input_dir}."
            )

    frames = []
    for fp in yhat_files:
        df = read_prediction_csv(fp)


        if len(df.columns) > 0 and (df.columns[0] == "" or str(df.columns[0]).startswith("Unnamed")):
            df = df.drop(columns=[df.columns[0]])


        if "weight" in df.columns and "w" not in df.columns:
            df = df.rename(columns={"weight": "w"})


        if "date" not in df.columns:
            d = _parse_yyyymmdd_from_filename(fp)
            if d is None:
                raise ValueError(f"Cannot infer date for file without 'date' column: {fp}")
            df["date"] = d

        required = {"stock_code", "date", "yhat", "y", "w"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {fp}; got {list(df.columns)}")

        df = df.loc[:, ["date", "stock_code", "yhat", "y", "w"]].copy()
        df["date"] = df["date"].astype(int)


        if start is not None:
            df = df[(df["date"] >= start) & (df["date"] <= end)]

        if len(df) > 0:
            frames.append(df)

    if not frames:
        empty = pd.DataFrame()
        return empty, empty, empty

    all_df = pd.concat(frames, ignore_index=True)


    all_df = all_df.drop_duplicates(subset=["date", "stock_code"], keep="last")

    all_df = all_df.set_index(["date", "stock_code"]).sort_index()
    yhat_df = all_df[["yhat"]].copy()
    y_df = all_df[["y"]].copy()
    w_df = all_df[["w"]].copy()

    return yhat_df, y_df, w_df


def run_analysis(yhat_dir,split_dates):
    split1, split2, split3 = split_dates
    results = {}
    for i_split, split in enumerate[Any]([split1, split2, split3]):
        split_dic = {}
        split_dic['date_range'] = split
        try:
            split_yhat_dir = os.path.join(yhat_dir, f'split_{i_split+1}/yhat')
            yhat_df, y_df, w_df = read_data(split_yhat_dir, start_date=split[0], end_date=split[1])
            evaluator = ICEvaluator(
                y_true=y_df.values,
                y_hat=yhat_df.values,
                w=w_df.values,
                dates=y_df.index.values,
                stocks=y_df.columns.values,
            )
            split_dic['metrics'] = evaluator.evaluate()
        except FileNotFoundError as e:
            split_dic['metrics'] = {'error': str(e)}
        results[f'split_{i_split}'] = split_dic
    return results
