# DASH

This repository contains the implementation and experimental code for DASH.


## Repository structure

```text
DASH/
├── data_preprocess/
│   ├── Non_PIT/
│   │   ├── preprocess.py
│   │   ├── raw_data_schema.json
│   │   └── README.md
│   └── PIT/
│       ├── pit_preprocess.py
│       ├── raw_data_schema.json
│       └── README.md
├── Dockerfile
├── requirement.txt
├── run_one_experiment.py
├── run_one_experiment_from_config.py
├── scripts/
│   ├── PIT/
│   │   ├── QQQ/config.yaml
│   │   └── SPY/config.yaml
│   ├── Non_PIT/
│   │   ├── QQQ/config.yaml
│   │   ├── SPY/config.yaml
│   │   └── crypto/config.yaml
│   └── README.md
├── experiments/
│   └── base/
└── dash/
    ├── cli/
    ├── core/
    ├── data/
    ├── execution/
    ├── llm/
    ├── metrics/
    └── search/
```

- `data_preprocess/` contains data preprocessing scripts.
- `experiments/base/` contains the base training and evaluation pipeline.
- `dash/` contains the DASH search, execution, data, LLM, and metric components. See [`dash/README.md`](dash/README.md) for the purpose of each file.
- `scripts/` contains standalone configurations for each universe. See [`scripts/README.md`](scripts/README.md) for their paths and run commands.
- `Dockerfile` defines the experiment execution environment.


## Run

From the repository root, install the Python dependencies and build the configured Docker image:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
docker build -t dash:latest .
```

Preprocess the data as described in [scripts/README.md](scripts/README.md), then run a matching config:

```bash
export OPENAI_API_KEY=<your-api-key>
python -m dash.cli.run_from_config scripts/PIT/QQQ/config.yaml
```

*The `QQQ` dataset name used in the code and configurations corresponds to the
NASDAQ-100 dataset in the paper.