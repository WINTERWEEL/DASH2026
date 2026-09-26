# DASH

This repository contains the implementation and experimental code for DASH.

## Repository structure

```text
DASH/
├── config.yaml
├── Dockerfile
├── requirement.txt
├── run_one_experiment.py
├── run_one_experiment_from_config.py
├── experiments/
│   └── base/
└── qagent/
    ├── cli/
    ├── core/
    ├── data/
    ├── execution/
    ├── llm/
    ├── metrics/
    └── search/
```

- `config.yaml` defines the experiment, data paths, model provider, search settings, and output directory.
- `experiments/base/` contains the base training and evaluation pipeline.
- `qagent/` contains the DASH search, execution, data, LLM, and metric components.
- `Dockerfile` defines the experiment execution environment.

## Run

From the repository root, install the Python dependencies and build the configured Docker image:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
docker build -t qagent:latest .
```

Before running, update the dataset paths under `TASK PROTOCOL CONFIG` in `config.yaml` and set the API credential required by the selected LLM provider. The default configuration uses OpenAI:

```bash
export OPENAI_API_KEY=<your-api-key>
python -m qagent.cli.run_from_config config.yaml
```

The equivalent launcher is:

```bash
python run_one_experiment_from_config.py config.yaml
```

Command-line arguments can override values loaded from `config.yaml`. For example:

```bash
python -m qagent.cli.run_from_config config.yaml --output_dir ./outputs/run_01
```
