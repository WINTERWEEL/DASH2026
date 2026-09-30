# dash

Search, diagnostics, and experiment execution for DASH. Configurations live in
`scripts/{PIT,Non_PIT}/<dataset>/config.yaml`. Preprocess the data
first, then run from the repository root:

```bash
python -m dash.cli.run_from_config scripts/PIT/QQQ/config.yaml
```

File guide (generated `__pycache__/` directories are omitted):

```text
dash/
├── README.md                         # Entry point and file guide
├── __init__.py                       # Package marker
├── cli/                              # Command-line entry points
│   ├── __init__.py                   # Package marker
│   ├── run.py                        # Start an experiment from CLI arguments
│   └── run_from_config.py            # Load YAML, apply CLI overrides, and start a run
├── core/                             # Experiment orchestration
│   ├── __init__.py                   # Package marker
│   ├── manifest.py                   # Configuration models and YAML loading
│   └── runner.py                     # Initialization, search loop, resume, and final selection
├── data/                             # Data loading and alignment
│   ├── __init__.py                   # Package marker
│   ├── loading.py                    # Load inputs and predictions, cache data, and manage splits
│   ├── panel.py                      # Preserve string IDs, normalize indices, and reject duplicates
│   └── pit.py                        # Validate PIT datasets and describe their data contract
├── execution/                        # Candidate execution and checks
│   ├── __init__.py                   # Package marker
│   ├── edit_scope.py                 # Allowed files for factor, model, and mixed edits
│   ├── factor_validation.py          # Check factor code, output contracts, and future dependence
│   └── sandbox.py                    # Prepare Docker runs and execute smoke/full experiments
├── llm/                              # LLM clients and diagnostic workflows
│   ├── __init__.py                   # Package marker
│   ├── base.py                       # Abstract LLM interface
│   ├── client.py                     # Model requests, retries, response parsing, and errors
│   ├── embedding.py                  # Text embeddings for metric retrieval
│   ├── token_usage.py                # Token accounting by component and model
│   ├── analysis/
│   │   ├── __init__.py               # Export prediction loading and analysis tools
│   │   └── tools.py                  # Prediction loading, IC, distribution, and temporal diagnostics
│   ├── factors/
│   │   ├── __init__.py               # Export FactorsBase
│   │   └── base.py                   # Factor generation, IC filtering, clustering, storage, and application
│   ├── prompts/
│   │   ├── __init__.py               # Package marker
│   │   ├── gen_observation.py        # Generate observations with metric evidence references
│   │   ├── gen_hypothesis.py         # Generate hypotheses, factual premises, and diagnostic criteria
│   │   ├── gen_metrics.py            # Plan supplemental metrics for diagnostic criteria
│   │   ├── gen_hypo_verdict.py       # Judge hypotheses from the available evidence
│   │   ├── gen_solution.py           # Generate factor or model intervention plans
│   │   ├── gen_mixed_solution.py     # Generate coordinated factor and model interventions
│   │   ├── gen_solution_from_metrics_directly.py  # Generate solutions without hypothesis diagnosis
│   │   └── gen_factor.py             # Generate factor code and summarize the existing factor catalog
│   ├── proposals/
│   │   ├── __init__.py               # Export the model code proposal entry point
│   │   └── codebase.py               # Propose allowed code edits, validate them, and repair failures
│   ├── review/
│   │   ├── __init__.py               # Export factor debugging and solution ranking
│   │   ├── debugger.py               # Validate factor functions and request LLM repairs
│   │   └── judge.py                  # Rank candidate intervention plans
│   └── state/
│       ├── __init__.py               # Export states, data models, and workflow functions
│       ├── base.py                   # State data, diagnostic metrics, and artifact persistence
│       ├── legacy.py                 # FactorSearchState: assemble factor inputs and run training/evaluation
│       ├── models.py                 # Observations, hypotheses, solutions, metric requests, and reasoning steps
│       ├── experiment_snapshot.py    # Summarize the current model, dataset, and factors for diagnosis
│       ├── evidence.py               # Resolve metric references, check premises, and organize evidence
│       └── workflow.py               # Connect observations, hypotheses, metrics, verdicts, and solutions
├── metrics/                          # Scores and callable diagnostic metrics
│   ├── __init__.py                   # Export SkillLibrary
│   ├── metric_schema.py             # Compute split metrics and the four diagnostic scores
│   ├── factor_metrics.py            # Factor IC, correlations, and feature-to-label lag alignment
│   ├── operators.py                 # Weighted correlations, ranks, and temporal statistics
│   ├── expression_eval.py           # Execute metric functions in a process with a timeout
│   ├── skill_library.py             # Load, retrieve, generate, and evaluate requested metrics
│   ├── skill_registry.json          # Built-in metric descriptions and function code
│   ├── metric_debugger.py           # Generate or repair metric code and validate its output
│   └── utils.py                     # Numeric aggregation, name parsing, and score formatting
└── search/                           # Search strategies and history
    ├── __init__.py                   # Package marker
    ├── transition_tree.py           # Observe, hypothesize, verify, propose, and execute
    ├── normal_tree.py               # Direct metric-to-solution mode when TransitionTree.enable=false
    ├── map_elites.py                # Diagnostic bins, admission, diversity, and parent sampling
    └── expansion_memory.py          # Persist expansion history, pending solutions, and execution records
```
