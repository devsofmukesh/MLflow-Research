# Wine Quality — Ridge / Lasso / ElasticNet (MLflow)

Trains and evaluates Ridge, Lasso, and ElasticNet regressors against a `DummyRegressor`
baseline on the wine quality dataset, logging params, metrics, artifacts, and registered
models to MLflow.

## Files

- **`main.py`** — the actual pipeline. Runs all three models internally by default;
  pass `--model` to run just one.
- **`MLproject`** — MLflow Project definition. This is the single entry point:
  `mlflow run` invokes `main.py` with no `--model`, so all three models run in one process.
- **`run.py`** — alternative driver. Spawns three separate `main.py` subprocesses, one per
  model (using `--model` internally). Use this when you want process-level isolation —
  e.g. rerunning just one model later, or backgrounding them independently.

`main.py` and `run.py` both take `alpha` / `l1_ratio` as JSON-encoded lists of the same length
(paired index-by-index, not a full grid).

## Setup

```bash
uv sync
```

Make sure these are listed as dependencies in `pyproject.toml`: `mlflow`, `scikit-learn`,
`pandas`, `numpy`, `matplotlib`, `seaborn`, `colorlog`, `joblib`, `cloudpickle`.

## Running

### All three models, one process, defaults built in
```bash
uv run main.py
```

### All three models, explicit hyperparameters
```bash
uv run main.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
```

### Just one model
```bash
uv run main.py --model ridge --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
```
`--model` accepts `ridge`, `lasso`, or `elasticnet`.

### One subprocess per model, via `run.py`
```bash
uv run run.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
```
`run.py` calls `sys.executable` internally, so it automatically reuses whatever interpreter
`uv run` is already using — no extra setup needed.

### Through the MLflow Project (the actual "single entry point")
```bash
uv run mlflow run . -e MLFlow_Research
```
(the first `run` is uv's, the second is mlflow's own subcommand — not a typo)

Override the defaults at the CLI:
```bash
uv run mlflow run . -e MLFlow_Research -P alpha="[0.01,0.1,0.5]" -P l1_ratio="[0.2,0.5,0.8]"
```

By default `mlflow run` builds its own environment from `python_env: python_env.yaml` in
`MLproject`, separate from whatever `uv` manages — confirm that file exists and lists the
right versions, or this fails during environment setup rather than inside `main.py`.

Since this project already uses `uv`, it's usually simpler to have `mlflow run` use `uv`
directly as its environment manager instead of building a second, separate one:
```bash
uv run mlflow run . -e MLFlow_Research --env-manager uv
```
Or skip environment creation entirely and just use whatever's already active:
```bash
uv run mlflow run . -e MLFlow_Research --env-manager local
```

## Viewing results
```bash
uv run mlflow ui
```
Then open http://localhost:5000 (or your configured tracking URI).