# Packaging an ML Pipeline as an MLflow Project

An example of turning a training pipeline into a reproducible **[MLflow Project](https://mlflow.org/docs/latest/projects.html)**. The pipeline trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset against a `DummyRegressor` baseline, logs and registers each as a custom PyFunc model, and validates it against the baseline with metric thresholds. An `MLproject` file and a `python_env.yaml` wrap it so anyone can launch it with a single `mlflow run` command, with parameters passed on the command line.

There are three ways to run the same pipeline: directly with Python, through `mlflow run`, or one subprocess per model with `run.py`.

---

## How the Workflow Works

```mermaid
flowchart LR
    U["mlflow run . -e MLFlow_Research<br/>-P alpha=... -P l1_ratio=..."] --> P["MLproject<br/>reads entry point + params"]
    P --> V["python_env.yaml<br/>(or uv / local env)"]
    V --> M["python main.py<br/>--alpha --l1_ratio"]
    R["run.py<br/>one subprocess per model"] -.->|"--model ridge, lasso, elasticnet"| M
    M --> E["Per experiment x per pair:<br/>train baseline + candidate,<br/>log + register PyFunc models"]
    E --> C["mlflow.evaluate<br/>+ threshold validation"]
    C --> T["Tag run: meets_validation_threshold<br/>save model to models/"]

    classDef proj fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff

    class U,P,V,R proj
    class M,E model
    class C,T mlflow
```

1. **Launch**: `mlflow run` reads `MLproject`, picks the `MLFlow_Research` entry point, fills in its `alpha` and `l1_ratio` parameters, builds the environment, and runs `python main.py --alpha ... --l1_ratio ...`.
2. **Close the parent run**: `mlflow run` starts a parent run for the project. `main.py` ends it first, so each model run becomes a normal top-level run in its experiment.
3. **Train**: for each of `experiment_ridge`, `experiment_lasso` and `experiment_elasticnet`, and for each `(alpha, l1_ratio)` pair, fit a baseline `DummyRegressor` and the tuned model and score both on the test set (RMSE / MAE / R²). `alpha` and `l1_ratio` are **zipped**, so 3 values of each give 3 runs per experiment.
4. **Log and register**: wrap both models in a custom `SklearnWrapper`, log them with `mlflow.pyfunc.log_model`, and register them as `baseline_<model>_model-api` and `sklearn_<model>_model-api` in the Model Registry.
5. **Evaluate and validate**: `mlflow.evaluate` scores both models, the candidate also gets two custom metrics and a predicted-vs-actual scatter plot, and `mlflow.validate_evaluation_results` checks `mean_squared_error` against a threshold (absolute `0.6`, minimum absolute change `0.01`, minimum relative change `0.05` versus the baseline). The run is tagged `meets_validation_threshold` = `True` or `False`.
6. **Save locally**: a standard sklearn-flavour copy goes to `models/<Model>_<alpha>[_<l1_ratio>]/<timestamp>/`.

### The MLflow Project files

**`MLproject`**

```yaml
name: mlflow-research
python_env: python_env.yaml
entry_points:
  MLFlow_Research:
    parameters:
      alpha:    { type: str, default: "[0.01,0.1,0.5]" }
      l1_ratio: { type: str, default: "[0.2,0.5,0.8]" }
    command: >
      python main.py --alpha {alpha} --l1_ratio {l1_ratio}
```

Parameters are strings holding JSON lists, which `main.py` parses with `json.loads`.

**`python_env.yaml`** pins Python `3.13.13`, the build tools (`pip`, `setuptools`, `wheel`) and installs `-r requirements.txt`.

---

## Models and Hyperparameters

| Model | Experiment | Hyperparameters swept |
|---|---|---|
| `Ridge` | `experiment_ridge` | `alpha` |
| `Lasso` | `experiment_lasso` | `alpha` |
| `ElasticNet` | `experiment_elasticnet` | `alpha`, `l1_ratio` |

Defaults: `alpha = [0.01, 0.1, 0.5]`, `l1_ratio = [0.2, 0.5, 0.8]`, paired by position.

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

---

## Project Structure

```
.
├── README.md           # Project overview, setup, and usage docs (this file)
├── MLproject           # MLflow Project definition and the MLFlow_Research entry point
├── python_env.yaml     # Environment that `mlflow run` builds by default
├── main.py             # Pipeline: train, log, register, evaluate, validate, save
├── run.py              # Driver: runs main.py once per model in separate subprocesses
├── pyproject.toml      # Project metadata + dependencies (uv-managed)
├── requirements.txt    # Dependency list referenced by python_env.yaml
├── uv.lock             # Locked dependency versions
└── .python-version     # Pinned Python version
```

`data/`, `coefficients/`, `predictions/`, `models/`, `mlruns/` and `mlflow.db` are created when you run the pipeline.

---

## Prerequisites

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)**, a fast Python package manager (or plain `pip`)
- Internet access on the first run, to download the dataset

---

## Setup with uv

1. **Install uv** (if you don't already have it):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repo and move into it**:
   ```bash
   git clone <your-repo-url>
   cd mlflow-research
   ```

3. **Create a virtual environment and install dependencies**:
   ```bash
   uv sync
   ```
   This creates a `.venv/` and installs everything pinned in `pyproject.toml` / `uv.lock`.

   `main.py` also imports `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib` and `cloudpickle`. They normally arrive as dependencies of `mlflow` and `shap`, but if you see an import error, add them:
   ```bash
   uv add scikit-learn pandas numpy matplotlib joblib cloudpickle
   ```

---

## Running the App

### Directly with Python

```bash
uv run main.py
uv run main.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
uv run main.py --model ridge        # just one model
```

`--model` accepts `ridge`, `lasso` or `elasticnet`. Without it, all three run in one process.

### As an MLflow Project

```bash
uv run mlflow run . -e MLFlow_Research --env-manager uv
```

The first `run` belongs to uv and the second to MLflow. Override the defaults with `-P`:

```bash
uv run mlflow run . -e MLFlow_Research --env-manager uv \
    -P alpha="[0.05,0.5]" -P l1_ratio="[0.3,0.7]"
```

| `--env-manager` | What it does |
|---|---|
| *(omitted)* | Builds a virtualenv from `python_env.yaml`, separate from uv's |
| `uv` | Uses uv to build the environment from the project's own dependencies (recommended here) |
| `local` | Skips environment creation and uses whatever is active |

### One subprocess per model

```bash
uv run run.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
```

`run.py` launches `main.py --model <name>` for `ridge`, `lasso` and `elasticnet` in turn, reusing the active Python interpreter. Both arguments are required. Use it for process-level isolation, for example to rerun one model later.

### Explore the results

```bash
uv run mlflow ui
```

Open <http://127.0.0.1:5000>, compare runs in each experiment, check each run's `meets_validation_threshold` tag, and browse the **Models** tab for the registered baseline and candidate models.

---

## Notes / Gotchas

- **`requirements.txt` doesn't match what `main.py` needs.** It reads like a Jupyter and OpenAI environment snapshot and doesn't list `mlflow`, `scikit-learn`, `pandas`, `numpy`, `seaborn`, `colorlog` or `shap`. `mlflow run` with the default `python_env.yaml` installs from it, so the run can fail at import time inside the new environment. Use `--env-manager uv` or `local`, or regenerate the file with `uv export --no-hashes > requirements.txt`.
- **`python_env.yaml` pins `3.13.13`.** `mlflow run` needs that exact interpreter available to build the virtualenv. Change it to match a version you have.
- **Hard-coded Python 3.10 in the model's Conda env.** `main.py` builds `conda_env` with `python=3.10`, while the project requires 3.13+. Change it if you plan to serve a model from its Conda env.
- **`alpha` and `l1_ratio` are zipped, not combined.** 3 alphas and 3 ratios give 3 runs, not 9. Switch to `itertools.product` for a full grid.
- **Models are registered before they are validated.** A model that fails the threshold is still in the registry. The `meets_validation_threshold` tag is the only signal.
- **Baseline pickle isn't cleaned up.** `main.py` deletes the temporary `sklearn_model_*.pkl` but leaves `baseline_model_<model>.pkl` in the project root.
- **Dataset is re-downloaded on every run** and overwrites the CSVs in `data/`.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default unless `MLFLOW_TRACKING_URI` is set.
