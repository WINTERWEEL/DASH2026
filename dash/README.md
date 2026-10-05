# dash

Search, diagnostics, and experiment execution for DASH. Configurations live in
`scripts/{PIT,Non_PIT}/<dataset>/config.yaml`. Preprocess the data
first, then run from the repository root:

```bash
python -m dash.cli.run_from_config scripts/PIT/QQQ/config.yaml
```


```text
dash/
├── README.md
├── __init__.py
├── cli/
│   ├── __init__.py
│   ├── run.py
│   └── run_from_config.py
├── core/                             # Experiment orchestration
│   ├── __init__.py
│   ├── manifest.py
│   └── runner.py
├── data/                             # Data loading and alignment
│   ├── __init__.py
│   ├── loading.py
│   ├── panel.py
│   └── pit.py
├── execution/                        # Candidate execution and checks
│   ├── __init__.py
│   ├── edit_scope.py
│   ├── factor_validation.py
│   └── sandbox.py
├── llm/                              # LLM clients and diagnostic workflows
│   ├── __init__.py
│   ├── base.py
│   ├── client.py
│   ├── embedding.py                  # Text embeddings for metric retrieval
│   ├── token_usage.py                # Token accounting by component and model
│   ├── analysis/
│   │   ├── __init__.py               # Export prediction loading and analysis tools
│   │   └── tools.py                  # Prediction loading, IC, distribution, and temporal diagnostics
│   ├── factors/
│   │   ├── __init__.py
│   │   └── base.py                   # Factor generation
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── gen_observation.py        # Generate observations
│   │   ├── gen_hypothesis.py         # Generate hypotheses
│   │   ├── gen_metrics.py            # Plan supplemental metrics for diagnostic criteria
│   │   ├── gen_hypo_verdict.py       # Judge hypotheses
│   │   ├── gen_solution.py           # Generate factor or model intervention plans
│   │   ├── gen_mixed_solution.py     # Generate factor and model interventions
│   │   ├── gen_solution_from_metrics_directly.py  # Generate solutions without hypothesis diagnosis
│   │   └── gen_factor.py
│   ├── proposals/
│   │   ├── __init__.py
│   │   └── codebase.py               # Propose allowed code edits
│   ├── review/
│   │   ├── __init__.py
│   │   ├── debugger.py               # Validate factor functions and request LLM repairs
│   │   └── judge.py                  # Rank candidate intervention plans
│   └── state/
│       ├── __init__.py
│       ├── base.py
│       ├── legacy.py
│       ├── models.py
│       ├── experiment_snapshot.py
│       ├── evidence.py
│       └── workflow.py
├── metrics/                          # Scores and callable diagnostic metrics
│   ├── __init__.py
│   ├── metric_schema.py             # Compute split metrics and the four diagnostic scores
│   ├── factor_metrics.py
│   ├── operators.py
│   ├── expression_eval.py
│   ├── skill_library.py             # Load, retrieve, generate, and evaluate requested metrics
│   ├── skill_registry.json
│   ├── metric_debugger.py
│   └── utils.py
└── search/                           # Search strategies and history
    ├── __init__.py
    ├── transition_tree.py           # Observe, hypothesize, verify, propose, and execute
    ├── normal_tree.py               # Direct metric-to-solution mode
    ├── map_elites.py
    └── expansion_memory.py
```
