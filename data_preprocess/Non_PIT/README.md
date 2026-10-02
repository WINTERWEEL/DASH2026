# Non-PIT preprocessing

## Data Resources

The fixed asset universes are provided as TXT files in [`Universe/`](Universe/):

- QQQ/NASDAQ: [`Universe/QQQ.txt`](Universe/QQQ.txt)
- SPY: [`Universe/SPY.txt`](Universe/SPY.txt)
- crypto: [`Universe/crypto.txt`](Universe/crypto.txt)

Historical daily open, high, low, close, and volume (OHLCV) data were downloaded
from TradingView through its API.


## Raw data format

Put one CSV file per asset in a directory. The asset identifier is derived from
the filename and converted to uppercase:

```text
raw_assets/
├── asset_a-1d.csv       # stock_code=ASSET_A
├── asset_b-1d.csv       # stock_code=ASSET_B
└── ...
```

CSV format (`symbol` is optional):

```csv
datetime,symbol,open,high,low,close,volume
2024-01-02 09:30:00,EXCHANGE:ASSET,100.0,102.0,99.0,101.0,1000000
```

The `symbol` column is optional and is not used as `stock_code`. OHLCV fields
are converted to numeric values; invalid or missing observations remain null in
the feature parquet.


## Install

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
```

## Run QQQ1d

```bash
python -m data_preprocess.Non_PIT.preprocess \
  --dataset qqq1d \
  --input-dir ./data/raw/QQQ \
  --benchmark-file ./data/raw/index/qqq-1d.csv \
  --output-dir ./data/processed/QQQ1d
```

The QQQ1d default range is 2005-01-01 through 2025-10-31.

## Run SPY1d

```bash
python -m data_preprocess.Non_PIT.preprocess \
  --dataset spy1d \
  --input-dir ./data/raw/SPY \
  --benchmark-file ./data/raw/index/spy-1d.csv \
  --output-dir ./data/processed/SPY1d
```

The SPY1d default range is 2000-07-01 through 2025-10-31.

## Run crypto1d

```bash
python -m data_preprocess.Non_PIT.preprocess \
  --dataset crypto1d \
  --input-dir ./data/raw/crypto/1d \
  --output-dir ./data/processed/crypto1d
```

The crypto1d default range is 2020-01-01 through 2025-10-20. Its source files
use 19:00 or 20:00 New York display times for UTC-midnight bars. The converter
maps both forms to the correct UTC calendar date before building the daily
panel, so observations from both daylight-saving periods are retained.

Use `--start-date` and `--end-date` to override any preset. Existing outputs are
not replaced unless `--overwrite` is passed. Run the following for all options:

```bash
python -m data_preprocess.Non_PIT.preprocess --help
```

## Output

Each run writes:

```text
output_dir/
├── olhcv_parquet.parquet
├── beta_adjusted_return_parquet.parquet
├── w_parquet.parquet
├── qqq-1d.csv, spy-1d.csv, or btc_market_1d.csv
└── manifest.json
```

The three parquet files have the same unique, sorted `(date, stock_code)`
MultiIndex:

- `olhcv_parquet.parquet`: `open`, `high`, `low`, `close`, `volume`;
- `beta_adjusted_return_parquet.parquet`: beta-adjusted `return5`;
- `w_parquet.parquet`: binary target-validity flag `w`.

The output is a complete date-by-asset panel. Missing pre-listing or unavailable
OHLCV rows remain null. Invalid labels are stored as `return5=0` with `w=0`.
The normalized benchmark CSV is suitable for `dataset.index_path` in DASH.

## Target calculation

The target is calculated as follows:

1. Calculate each asset and benchmark forward return as
   `close.shift(-5) / close - 1`.
2. Clip the benchmark forward return to `[-0.3, 0.3]`.
3. At the first row of each month, estimate an OLS beta from the preceding 252
   stamped return rows, requiring at least 20 paired observations.
4. Calculate `asset_return - beta * benchmark_return` and clip it to
   `[-0.3, 0.3]`.


Set the following fields under `TASK PROTOCOL CONFIG` in the matching
`scripts/Non_PIT/<dataset>/config.yaml`:

```yaml
dataset:
  x_path: ./data/processed/QQQ1d/olhcv_parquet.parquet
  y_path: ./data/processed/QQQ1d/beta_adjusted_return_parquet.parquet
  w_path: ./data/processed/QQQ1d/w_parquet.parquet
  index_path: ./data/processed/QQQ1d/qqq-1d.csv
```
