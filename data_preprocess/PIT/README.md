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
point-in-time (PIT) dataset consumed by DASH. Raw market data is not included
because it is subject to the data provider's license.

## Raw data format

Place the following seven files in one directory:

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
output period. There must be no overlapping `(date, permno)` rows between the
DSF, CIZ, and label-tail files.

The membership file requires these columns:

| Column | Meaning |
| --- | --- |
| `index_cohort` | `NASDAQ-100` or `S&P-500` |
| `permno` | Stable CRSP security identifier |
| `start_date` | Inclusive membership start date |
| `end_date` | Inclusive membership end date |
| `mapping_status` | Only `candidate_unique` rows are used |

It may additionally contain `membership_identifier`, `source_ticker`,
`mapping_method`, `confidence`, and `validity_kind`. Missing optional columns
are recorded as null in the processed membership audit.

The DSF parquet files require:

```text
permno, date, openprc, askhi, bidlo, prc, vol, cfacpr, cfacshr
```

The CIZ and label-tail parquet files require:

```text
permno, dlycaldt, dlyopen, dlyhigh, dlylow, dlyclose, dlyvol, dlyfacprc
```

Raw date columns must represent calendar dates without an intraday timestamp;
the preprocessor adds the experiment's 09:30 timestamp. Dates must be parseable
by pandas. Identifiers must be integer-like, and market data columns must be
numeric or null. The same contract is available in
[`raw_data_schema.json`](raw_data_schema.json).

Example membership rows before gzip compression:

```csv
index_cohort,permno,start_date,end_date,mapping_status,source_ticker
NASDAQ-100,10001,2018-01-02,2020-12-31,candidate_unique,EXAMPLE_A
NASDAQ-100,10002,2020-01-02,2023-12-29,candidate_unique,EXAMPLE_B
```

Example DSF row:

```text
permno=10001, date=2020-01-02, openprc=10.0, askhi=10.5,
bidlo=9.8, prc=10.2, vol=100000, cfacpr=1.0, cfacshr=1.0
```

Example CIZ row:

```text
permno=10001, dlycaldt=2025-01-02, dlyopen=20.0, dlyhigh=20.5,
dlylow=19.8, dlyclose=20.2, dlyvol=120000, dlyfacprc=1.0
```

The identifiers and values above are synthetic and illustrate only the schema.

## Processing behavior

- Membership intervals are expanded to a business-day grid and only active
  members are retained. A missing row means that the security is outside that
  day's universe.
- DSF prices are transformed with `abs(price) / cfacpr`, and DSF volume with
  `abs(vol) * cfacshr`. CIZ prices use `abs(price) / dlyfacprc`.
- Forward returns are `close.shift(-h) / close - 1`.
- Benchmark returns are clipped to `[-0.3, 0.3]`.
- The beta is updated monthly with linear regression over the preceding 252
  stamped return rows, requiring at least 20 paired observations by default.
- The target is `asset_return - beta * benchmark_return`, clipped to
  `[-0.3, 0.3]`. Invalid targets are stored as zero with `w=0`.

CRSP cumulative adjustment factors are ex-post data products. Dated membership
is represented point-in-time, but adjusted absolute price levels should not be
described as a fully as-known corporate-action representation. The generated
manifest records this limitation.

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

For SPY, change the cohort and output directory:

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

Existing outputs are not replaced unless `--overwrite` is passed. Use
`python -m data_preprocess.PIT.pit_preprocess --help` for all options.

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

`membership_intervals.parquet` preserves the admitted membership intervals.
The benchmark CSV supplies `datetime`, `symbol`, `open`, `high`, `low`, `close`,
and `volume`. `manifest.json` records the parameters, output statistics, file
hashes, and data caveats.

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
