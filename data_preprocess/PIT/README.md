# Point-in-time data preprocessing

## Data Resources

Historical index membership lists were obtained from the following GitHub
repositories:

- S&P 500: [fja05680/sp500](https://github.com/fja05680/sp500).
- Nasdaq-100: [unliftedq/index-constitution](https://github.com/unliftedq/index-constitution),
  using `history/nasdaq100.csv`.

Historical market price and volume data were downloaded through the TradingView
API.

## Overview

This directory converts a CRSP-style raw equity bundle into the sparse
point-in-time (PIT) dataset consumed by DASH.

## Raw data format


```text
raw_bundle/
├── membership_id_links.csv.gz
├── prices_crsp_dsf.parquet
├── prices_crsp_ciz.parquet
├── prices_crsp_ciz_label_tail.parquet
├── benchmarks_crsp_dsf.parquet
├── benchmarks_crsp_ciz.parquet
└── benchmarks_crsp_ciz_label_tail.parquet
```

`prices_*` contains constituent-security rows. `benchmarks_*` contains QQQ
(PERMNO 86755) and/or SPY (PERMNO 84398). The `*_label_tail` files contain the
extra dates needed to calculate forward returns at the end of the requested
output period.

The membership file requires these columns:

| Column | Meaning |
| --- | --- |
| `index_cohort` | `NASDAQ-100` or `S&P-500` |
| `permno` | Stable CRSP security identifier |
| `start_date` | Inclusive membership start date |
| `end_date` | Inclusive membership end date |
| `mapping_status` | Only `candidate_unique` rows are used |



## Processing behavior



  `abs(vol) * cfacshr`. CIZ prices use `abs(price) / dlyfacprc`.
- The beta is updated monthly with linear regression over the preceding 252
  stamped return rows, requiring at least 20 paired observations by default.
- The target is `asset_return - beta * benchmark_return`, clipped to
  `[-0.3, 0.3]`.


## Install and run

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
```

Generate the QQQ dataset:

```bash
python -m data_preprocess.PIT.pit_preprocess \
  --bundle-dir ./data/raw/pit_bundle \
  --output-dir ./data/processed/QQQ1d_PIT \
  --cohort QQQ
```

For SPY,

```bash
python -m data_preprocess.PIT.pit_preprocess \
  --bundle-dir ./data/raw/pit_bundle \
  --output-dir ./data/processed/SPY1d_PIT \
  --cohort SPY
```

The defaults reserve 2004 for beta warm-up, write 2005-01-01 through
2025-10-31, and read through 2025-11-07 to form the final five-day labels.
Override these dates when the raw bundle covers a different period:

```bash
python -m data_preprocess.PIT.pit_preprocess \
  --bundle-dir /path/to/raw_bundle \
  --output-dir /path/to/processed_dataset \
  --cohort QQQ \
  --warmup-start 2004-01-01 \
  --start-date 2005-01-01 \
  --end-date 2025-10-31 \
  --label-tail-end 2025-11-07
```


## Generated files

```text
processed_dataset/
├── olhcv_parquet.parquet
├── beta_adjusted_return_parquet.parquet
├── w_parquet.parquet
├── universe_parquet.parquet
├── membership_intervals.parquet
├── qqq-1d.csv                 # or spy-1d.csv
└── manifest.json
```

The first four parquet files have exactly the same unique, sorted two-level
MultiIndex named `(date, stock_code)`:

- `olhcv_parquet.parquet`: float32 columns `open`, `high`, `low`, `close`, and
  `volume`;
- `beta_adjusted_return_parquet.parquet`: float32 `return5` target;
- `w_parquet.parquet`: float32 binary `w` target-validity flag;
- `universe_parquet.parquet`: float32 `in_universe`, always 1 for stored rows.


## Use the processed data in DASH

`scripts/PIT/QQQ/config.yaml` points to the QQQ paths shown above. For a
different output directory, update these fields under `TASK PROTOCOL CONFIG`:

```yaml
dataset:
  pit:
    enabled: true
    universe_path: ./data/processed/QQQ1d_PIT/universe_parquet.parquet
    membership_intervals_path: ./data/processed/QQQ1d_PIT/membership_intervals.parquet
    manifest_path: ./data/processed/QQQ1d_PIT/manifest.json
    entity_id: PERMNO
    membership_semantics: dated_candidate_unique_membership
    missing_row_semantics: outside_daily_universe
    require_variable_universe: true
  x_path: ./data/processed/QQQ1d_PIT/olhcv_parquet.parquet
  y_path: ./data/processed/QQQ1d_PIT/beta_adjusted_return_parquet.parquet
  w_path: ./data/processed/QQQ1d_PIT/w_parquet.parquet
  index_path: ./data/processed/QQQ1d_PIT/qqq-1d.csv
```

DASH validates exact feature/target/weight/universe index equality before an
experiment starts.
