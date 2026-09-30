# Experiment configurations

- `data_preprocess/`: data preprocessing scripts, split into `PIT/` and `Non_PIT/`.
- `scripts/PIT/`: point-in-time equity configurations.
- `scripts/Non_PIT/`: fixed-universe equity and crypto configurations.
- `experiments/base/`: model training and evaluation.
- `dash/`: search and experiment execution.



Run from the **DASH repository root**: first preprocess the data, then run the
matching config. Replace raw-data paths as needed.

```bash
# PIT QQQ; replace QQQ with SPY in both commands for PIT SPY.
python -m data_preprocess.PIT.pit_preprocess --bundle-dir ./data/raw/pit_bundle --output-dir ./data/processed/QQQ1d_PIT --cohort QQQ
python run_one_experiment_from_config.py scripts/PIT/QQQ/config.yaml

# Non-PIT QQQ; replace QQQ/qqq with SPY/spy in both commands for SPY.
python -m data_preprocess.Non_PIT.preprocess --dataset qqq1d --input-dir ./data/raw/QQQ --benchmark-file ./data/raw/index/qqq-1d.csv --output-dir ./data/processed/QQQ1d
python run_one_experiment_from_config.py scripts/Non_PIT/QQQ/config.yaml

# Crypto
python -m data_preprocess.Non_PIT.preprocess --dataset crypto1d --input-dir ./data/raw/crypto/1d --output-dir ./data/processed/crypto1d
python run_one_experiment_from_config.py scripts/Non_PIT/crypto/config.yaml
```

Raw-data formats: [PIT](../data_preprocess/PIT/README.md) /
[Non-PIT](../data_preprocess/Non_PIT/README.md). If you change the processed-data
output directory, update the matching config's data paths.
