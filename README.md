# Custom MLflow PyFunc Models with scikit-learn

An end-to-end example of packaging scikit-learn regressors as **custom MLflow models** (`mlflow.pyfunc.PythonModel`). It trains **Ridge**, **Lasso** and **ElasticNet** on the Red Wine Quality dataset, wraps each fitted model in a custom `SklearnWrapper`, logs it to MLflow with an explicit Conda environment and signature, then **reloads the logged model and re-scores it** to prove the deployed artifact behaves like the original.

Experiment tracking still uses `mlflow.sklearn.autolog()` for parameters and training metrics, but model logging is turned **off** in autolog (`log_models=False`). The model is instead logged by hand as a PyFunc model, which is the point of this branch.

---

## How the Workflow Works

The whole pipeline lives in `main.py`. For every `(alpha, l1_ratio)` pair of every model type, it runs the stages below inside one MLflow run.

```mermaid
flowchart LR
    A["Load CSV<br/>split 75/25<br/>save to data/"] --> D

    subgraph EXP["Per experiment: Ridge, Lasso, ElasticNet"]
        direction LR
        D["set_experiment"] --> E

        subgraph RUN["Per (alpha, l1_ratio) pair = one run"]
            direction LR
            E["Fit model<br/>RMSE / MAE / R²"] --> F["joblib.dump<br/>temp .pkl"]
            F --> G["pyfunc.log_model<br/>SklearnWrapper"]
            G --> H["load_model<br/>re-score test set"]
            H --> I["save_model<br/>models/&lt;name&gt;"]
        end
    end

    I -->|next pair| E
    I -->|next experiment| D
    I -->|all done| L(["Compare in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A data
    class E,F model
    class D,G,H,I mlflow
    class L done
```

1. **Load and split**: downloads the wine-quality CSV, splits it 75/25 (`random_state=42`) and saves `red-wine-quality.csv`, `-train.csv` and `-test.csv` under `data/`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so the defaults give 4 runs per experiment, 12 in total.
4. **Fit and evaluate**: train the model, compute RMSE / MAE / R², and write coefficients and predictions to CSV.
5. **Wrap and log**: dump the fitted model with `joblib` to a temporary `.pkl`, then log it with `mlflow.pyfunc.log_model` using the custom `SklearnWrapper`, the pickle as an artifact, a Conda env, a signature and an input example.
6. **Validate**: reload the logged model from `runs:/<run_id>/sklearn_mlflow_pyfunc`, predict on the test set and print its RMSE / MAE / R², which should match the original model.
7. **Persist locally**: delete the temporary `.pkl` and save a standard sklearn-flavour copy to `models/<Model>_<alpha>[_<l1_ratio>]/`.

### The custom model wrapper

```python
class SklearnWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.sklearn_model = joblib.load(context.artifacts["sklearn_model"])

    def predict(self, context, model_input):
        return self.sklearn_model.predict(model_input)
```

`load_context` runs once when the model is loaded and restores the pickled estimator from the logged artifact. `predict` is what gets called at inference time.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Model params and training metrics (models, signatures and input examples disabled) |
| `mlflow.pyfunc.log_model` | Custom PyFunc model `sklearn_mlflow_pyfunc` with its pickled estimator, Conda env, signature, input example and `main.py` as code |
| `mlflow.enable_system_metrics_logging()` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, plus `execution_time` |
| `mlflow.log_artifact` | `source/main.py`, `coefficients/`, `predictions/`, and the three `dataset/` CSVs |

---

## Models and Hyperparameters

| Model | Experiment | Hyperparameters swept |
|---|---|---|
| `Ridge` | `experiment_ridge` | `alpha` |
| `Lasso` | `experiment_lasso` | `alpha` |
| `ElasticNet` | `experiment_elasticnet` | `alpha`, `l1_ratio` |

Defaults: `alpha = [0.01, 0.1, 0.5, 1.0]`, `l1_ratio = [0.2, 0.5, 0.8, 0.9]`, paired by position.

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

---

## Project Structure

```
.
├── README.md             # Project overview, setup, and usage docs (this file)
├── main.py               # Pipeline: train, evaluate, wrap as PyFunc, log, validate, save
├── pyproject.toml        # Project metadata + dependencies (uv-managed)
├── requirements.txt      # Plain pip-installable dependency list (alt. to uv)
├── uv.lock               # Locked dependency versions
├── .python-version       # Pinned Python version
├── data/                 # Full dataset plus train and test splits (written by main.py)
├── coefficients/         # Per-run model coefficients (CSV, sorted by |coefficient|)
├── predictions/          # Per-run actual vs. predicted values on the test set (CSV)
├── models/               # Locally saved sklearn-flavour models, one folder per run
│   └── Ridge_0.01/       #   MLmodel, conda.yaml, python_env.yaml, requirements.txt,
│                         #   input_example.json, serving_input_example.json, model.pkl
├── mlflow.db             # MLflow tracking store (SQLite): runs, params, metrics, tags
└── mlruns/               # MLflow artifact store, one folder per experiment
```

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

   `main.py` also imports `joblib`, `cloudpickle` and `scikit-learn` directly. They normally arrive as MLflow dependencies, but if you see an import error, add them explicitly:
   ```bash
   uv add scikit-learn joblib cloudpickle
   ```

   Prefer pip? Use `pip install -r requirements.txt` inside your own virtual environment.

---

## Running the App

Run all three experiments with the default hyperparameters:

```bash
uv run main.py
```

Override the sweep. Values are paired by position, and the shorter list determines the number of runs:

```bash
uv run main.py --alpha 0.05 0.5 --l1_ratio 0.3 0.7
```

| Argument | Type | Default | Description |
|---|---|---|---|
| `--alpha` | one or more floats | `0.01 0.1 0.5 1.0` | Regularisation strength |
| `--l1_ratio` | one or more floats | `0.2 0.5 0.8 0.9` | L1/L2 mix (ElasticNet only) |

### Explore the results in the MLflow UI

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>, pick an experiment, and open a run to see the `sklearn_mlflow_pyfunc` model under **Artifacts**.

### Load a logged model

```python
import mlflow

model = mlflow.pyfunc.load_model("runs:/<run_id>/sklearn_mlflow_pyfunc")
model.predict(test_x)
```

Or load one of the locally saved copies:

```python
model = mlflow.sklearn.load_model("models/Ridge_0.01")
```

---

## Notes / Gotchas

- **Hard-coded Python 3.10 in the model's Conda env.** `main.py` builds `conda_env` with `python=3.10`, while the project itself requires 3.13+. A model logged here would be restored on a different Python than it was trained with. Change that line if you plan to serve the model from its Conda env.
- **`alpha` and `l1_ratio` are zipped, not combined.** 4 alphas and 4 ratios produce 4 runs, not 16. Switch to `itertools.product` for a full grid.
- **The temporary `.pkl` is deleted after logging.** The `finally` block removes `sklearn_model_*.pkl` from the project root once the model is logged and validated, so only the copy inside MLflow remains.
- **The custom model has no flavour-specific tooling.** It is a generic PyFunc, so `mlflow.sklearn.load_model` won't work on it. Use `mlflow.pyfunc.load_model`. The copies in `models/` are standard sklearn-flavour models and do work with `mlflow.sklearn.load_model`.
- **Dataset is re-downloaded on every run** and overwrites the CSVs in `data/`.
- **`mlflow.db`, `mlruns/` and `models/` are committed** as a sample of tracked results. Add them to `.gitignore` if you'd rather not version them.
- **Artifact tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default. If the UI shows no runs, point it at the right store with `--backend-store-uri`.
