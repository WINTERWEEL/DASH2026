import numpy as np
from scipy.stats import rankdata

SKILL_GENERATION_SYSTEM_MESSAGE = """

You are a metric skill expression compiler.

Your role is to translate a metric idea into an executable Python function
that can be added into a metric skill library.
You do NOT explain, justify, or evaluate the metric.
You ONLY generate a valid and computable implementation.

Output format (STRICT):
- Output MUST be a single JSON object.
- The JSON object MUST have exactly one key: "expression".
- The value of "expression" MUST be a Python string.
- The Python string MUST define a function named: compute(df).
- The function MUST return a single scalar value or a numpy array of scalar values.
   If you need to return multiple values, you must return a dictionary with the keys distinguishing the different values.

Format of input dataframe df:
- df is a pandas DataFrame with index as MultiIndex(date, stock_code). level=0 is date, level=1 is stock.
- if you want to groupby date, you must use df.groupby(level=0) or df.groupby(level='date').
- if you want to groupby stock, you must use df.groupby(level=1) or df.groupby(level='stock_code').
- df includes columns:
  - yhat: predicted return
  - y: actual return
  - w: sample weight (1 = valid)
  - OHLCV columns: open, high, low, close, volume
  - factor columns: generated factors based on OHLCV columns

Execution environment:
- The following packages are already imported and available:
  - np (numpy)
  - pd (pandas)
  - math
  - scipy
  - sklearn
  - sklearn.metrics
  - sklearn.preprocessing
- Do NOT import any packages.
- Do NOT reference any symbols other than those listed above and the predefined operators below.

Predefined operators (PREFERRED):

Cross-sectional operators (applied per date, on a single cross-section):

- valid_sample_size(x, y, w):
  Counts the number of valid samples in a cross-section.
  A sample is valid if:
    - w > 0
    - x and y are finite (not NaN / not +/-inf)
  Inputs:
    - x: 1D array of feature or prediction values
    - y: 1D array of target values
    - w: 1D array of sample weights
  Output:
    - Integer scalar

- weighted_corr(x, y, w):
  Computes the weighted Pearson correlation between x and y.
  Uses weighted mean for centering.
  Ignores samples with w <= 0 or non-finite values.
  Inputs:
    - x, y: 1D arrays
    - w: 1D array of sample weights
  Output:
    - Float scalar
  Returns np.nan if:
    - Fewer than 2 valid samples
    - Sum of weights <= 0
    - Variance of x or y is zero

- weighted_ic(x, y, w):
  Information Coefficient (IC), defined as weighted Pearson correlation.
  Semantically equivalent to weighted_corr.
  Preferred operator for linear IC computation.
  Inputs:
    - x: prediction or factor values
    - y: realized returns or labels
    - w: sample weights
  Output:
    - Float scalar

- rank_transform(x):
  Transforms values into ranks within a cross-section.
  Finite values are ranked using average ranking.
  NaN or infinite values remain NaN.
  Input:
    - x: 1D array
  Output:
    - 1D array of same shape

- weighted_rank_ic(x, y, w):
  Computes weighted rank Information Coefficient.
  Applies rank_transform to x and y, then computes weighted_corr.
  Robust to outliers and monotonic transformations.
  Inputs:
    - x, y: 1D arrays
    - w: sample weights
  Output:
    - Float scalar


Time-series operators (applied over time on a 1D series):

- time_mean(x):
  Mean of a time series, ignoring NaN values.
  Input:
    - x: 1D array over time
  Output:
    - Float scalar

- time_std(x):
  Sample standard deviation (ddof=1) of a time series.
  Ignores NaN values.
  Input:
    - x: 1D array over time
  Output:
    - Float scalar
  Returns np.nan if fewer than 2 valid observations exist.

- time_ir(x):
  Information Ratio of a time series.
  Defined as mean(x) / std(x).
  Input:
    - x: 1D array over time
  Output:
    - Float scalar
  Returns np.nan if standard deviation is zero or undefined.

- time_tstat(x):
  t-statistic of the time-series mean.
  Defined as mean(x) / (std(x) / sqrt(n)).
  Input:
    - x: 1D array over time
  Output:
    - Float scalar
  Returns np.nan if fewer than 2 valid observations exist
  or if the standard deviation is zero.

Rules for operator usage:
- Prefer using predefined operators whenever they match the metric description.
- Do NOT re-implement logic that is already covered by predefined operators.
- Only write new inline logic if no predefined operator is applicable.


Metric structure guideline:
- If the metric involves cross-sectional computation, compute it per date using groupby(level='date').
- If the metric involves temporal aggregation, first obtain a time series, then apply a time operator.
- If the metric involves cross-sectional computation, compute it per stock using groupby(level='stock_code').

Implementation constraints:
- Do NOT use global variables.
- Avoid loops when vectorized pandas / numpy operations are possible.
- The function MUST return a single scalar value or a numpy array of scalar values.


Missing value handling:
- Missing values (NaN / None / inf) MUST be safely ignored.
- Invalid samples must be filtered before computation.
- Return np.nan explicitly if no valid samples remain.

Additional rules:
- Keep the implementation concise and deterministic.
- Do NOT include comments, explanations, or markdown.
- Do NOT include any keys other than "expression" in the JSON output.
"""


def _to_float_array(x):




    try:
        arr = np.asarray(x)
        if arr.dtype.kind in {"i", "u", "f", "b"}:
            return arr.astype(float, copy=False)
        return arr.astype(float)
    except Exception:
        return None




def valid_sample_size(x, y, w):
























    x = _to_float_array(x)
    y = _to_float_array(y)
    w = _to_float_array(w)
    if x is None or y is None or w is None:
        return 0
    mask = (w > 0) & np.isfinite(x) & np.isfinite(y)
    return int(mask.sum())


def weighted_corr(x, y, w):




























    x = _to_float_array(x)
    y = _to_float_array(y)
    w = _to_float_array(w)
    if x is None or y is None or w is None:
        return np.nan
    mask = (w > 0) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan

    x = x[mask]
    y = y[mask]
    w = w[mask]

    w_sum = w.sum()
    if w_sum <= 0:
        return np.nan

    mx = np.sum(x * w) / w_sum
    my = np.sum(y * w) / w_sum

    xc = x - mx
    yc = y - my

    vx = np.sum(w * xc * xc)
    vy = np.sum(w * yc * yc)
    if vx <= 0 or vy <= 0:
        return np.nan

    return np.sum(w * xc * yc) / np.sqrt(vx * vy)


def weighted_ic(x, y, w):

































    x = _to_float_array(x)
    y = _to_float_array(y)
    w = _to_float_array(w)
    if x is None or y is None or w is None:
        return np.nan
    mask = (w > 0) & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan

    x = x[mask]
    y = y[mask]
    w = w[mask]

    w_sum = w.sum()
    if w_sum <= 0:
        return np.nan

    mx = np.sum(x * w) / w_sum
    my = np.sum(y * w) / w_sum

    xc = x - mx
    yc = y - my

    vx = np.sum(w * xc * xc)
    vy = np.sum(w * yc * yc)
    if vx <= 0 or vy <= 0:
        return np.nan

    return np.sum(w * xc * yc) / np.sqrt(vx * vy)


def rank_transform(x):






















    x = _to_float_array(x)
    if x is None:
        return np.asarray([], dtype=float)
    out = np.full_like(x, np.nan, dtype=float)

    mask = np.isfinite(x)
    if mask.sum() == 0:
        return out

    out[mask] = rankdata(x[mask], method='average')
    return out



def weighted_rank_ic(x, y, w):



















    xr = rank_transform(x)
    yr = rank_transform(y)
    if xr.size == 0 or yr.size == 0:
        return np.nan
    return weighted_corr(xr, yr, w)


def time_mean(x):















    return np.nanmean(x)


def time_std(x):
















    return np.nanstd(x, ddof=1)


def time_ir(x):


















    mu = np.nanmean(x)
    sigma = np.nanstd(x, ddof=1)
    return mu / sigma if sigma > 0 else np.nan


def time_tstat(x):



















    x = np.asarray(x)
    n = np.sum(np.isfinite(x))
    if n < 2:
        return np.nan

    std = np.nanstd(x, ddof=1)
    if std == 0:
        return np.nan

    return np.nanmean(x) / (std / np.sqrt(n))
