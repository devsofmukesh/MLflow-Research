# Registering Models in the MLflow Model Registry

An example of **versioning models in the MLflow Model Registry**. It trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset alongside a `DummyRegressor` baseline, logs each as a custom PyFunc model, and **registers** them so every training run produces a new, numbered model version. The tuned models are then evaluated against the baseline with `mlflow.evaluate` and metric thresholds, and each run is tagged with the verdict.

Parameters and training metrics come from `mlflow.sklearn.autolog()` (with model logging switched off). The models are logged by hand as PyFunc models, which gives the registry a model URI to register.

---

## How the Workflow Works

The whole pipeline lives in `main.py`.

```mermaid
flowchart LR
    A["Load CSV<br/>split 75/25<br/>save to data/"] --> D

    subgraph EXP["Per experiment: Ridge, Lasso, ElasticNet"]
        direction LR
        D["set_experiment"] --> E

        subgraph RUN["Per (alpha, l1_ratio) pair = one run"]
            direction LR
            E["Fit baseline<br/>+ tuned model"] --> F["pyfunc.log_model<br/>baseline + candidate"]
            F --> G["register_model<br/>new registry versions"]
            G --> H["mlflow.evaluate<br/>both on test set"]
            H --> I{"validate vs<br/>baseline<br/>thresholds"}
            I -->|pass| J["tag: meets_validation_<br/>threshold = True"]
            I -->|fail| K["tag: meets_validation_<br/>threshold = False"]
        end
    end

    J --> L["save_model<br/>models/&lt;name&gt;/&lt;timestamp&gt;"]
    K --> L
    L -->|next pair / experiment| E
    L -->|all done| M(["Compare runs +<br/>browse Models tab"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef registry fill:#be185d,stroke:#831843,color:#fff
    classDef decision fill:#d97706,stroke:#92400e,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A data
    class E model
    class D,F,H,J,K,L mlflow
    class G registry
    class I decision
    class M done
```

1. **Load and split**: downloads the wine-quality CSV, splits it 75/25 (`random_state=42`) and saves the full, train and test CSVs under `data/`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so the defaults give 4 runs per experiment, 12 in total.
4. **Train two models**: a `DummyRegressor(strategy="mean")` baseline and the tuned linear model, both scored on the test set (RMSE / MAE / R²).
5. **Log as PyFunc**: each model is pickled with `joblib` and logged with `mlflow.pyfunc.log_model` through a custom `SklearnWrapper`, with a Conda env, signature and input example.
6. **Register**: `mlflow.register_model` registers each logged model by URI.
7. **Evaluate and validate**: `mlflow.evaluate` scores both models on the test set (the candidate also gets two custom metrics and a predicted-vs-actual scatter plot), then `mlflow.validate_evaluation_results` checks `mean_squared_error` against the baseline. The run is tagged `meets_validation_threshold` = `True` or `False`.
8. **Save locally**: a standard sklearn-flavour copy goes to `models/<Model>_<alpha>[_<l1_ratio>]/<timestamp>/`.

### The Model Registry

Each model type gets two registered models, and every run adds a **new version** to them:

| Registered model | Contents |
|---|---|
| `baseline_ridge_model-api`, `baseline_lasso_model-api`, `baseline_elasticnet_model-api` | The `DummyRegressor` baseline for that model type |
| `sklearn_ridge_model-api`, `sklearn_lasso_model-api`, `sklearn_elasticnet_model-api` | The tuned model for that model type |

`main.py` registers with `mlflow.register_model(model_uri=..., name=...)`, the **two-step** method: log first, register after. The commented-out `registered_model_name=` argument on `log_model` is the **one-step** alternative, which logs and registers in a single call.

A registered version's source is the run that produced it, so you can trace any version back to its hyperparameters, metrics and code.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Params and training metrics (model logging, signatures and input examples disabled) |
| `mlflow.pyfunc.log_model` | `baseline_sklearn_mlflow_pyfunc` and `sklearn_mlflow_pyfunc`, each with its pickled estimator, Conda env, signature and input example |
| `mlflow.register_model` | One new version per run in each of the two registered models for that model type |
| `mlflow.evaluate` | Built-in regression metrics, two custom metrics, and the scatter-plot artifact |
| `mlflow.enable_system_metrics_logging()` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, `meets_validation_threshold`, `execution_time` |
| `mlflow.log_artifact` | `source/main.py`, `coefficients/`, `predictions/`, and the three `dataset/` CSVs |

---

## Models and Hyperparameters

| Model | Experiment | Hyperparameters swept |
|---|---|---|
| `Ridge` | `experiment_ridge` | `alpha` |
| `Lasso` | `experiment_lasso` | `alpha` |
| `ElasticNet` | `experiment_elasticnet` | `alpha`, `l1_ratio` |

Defaults: `alpha = [0.01, 0.1, 0.5, 0.9]`, `l1_ratio = [0.2, 0.5, 0.8, 0.6]`, paired by position.

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

**Validation rule:** the candidate passes only if `mean_squared_error` is at most `0.6` and beats the baseline by at least `0.01` absolute and `5%` relative.

---

## Project Structure

```
.
├── README.md             # Project overview, setup, and usage docs (this file)
├── main.py               # Pipeline: train, log, register, evaluate, validate, save
├── pyproject.toml        # Project metadata + dependencies (uv-managed)
├── requirements.txt      # Plain pip-installable dependency list (alt. to uv)
├── uv.lock               # Locked dependency versions
└── .python-version       # Pinned Python version
```

`data/`, `coefficients/`, `predictions/`, `models/`, `mlruns/` and `mlflow.db` are created when you run the pipeline.

---

## Prerequisites

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)**, a fast Python package manager (or plain `pip`)
- Internet access on the first run, to download the dataset
- A tracking backend for the Model Registry. A database (such as SQLite) or a tracking server is the safest choice, and the registry is stored alongside your runs.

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
| `--alpha` | one or more floats | `0.01 0.1 0.5 0.9` | Regularisation strength |
| `--l1_ratio` | one or more floats | `0.2 0.5 0.8 0.6` | L1/L2 mix (ElasticNet only) |

### Explore the registry in the MLflow UI

```bash
uv run mlflow ui
```

Open <http://127.0.0.1:5000>, then:
- **Models** tab: open a registered model such as `sklearn_ridge_model-api` to see its versions and the run each came from.
- **Experiments** tab: filter runs with `tags.meets_validation_threshold = "True"` to see which models beat the baseline.

### Load a registered model

```python
import mlflow

model = mlflow.pyfunc.load_model("models:/sklearn_ridge_model-api/1")
model.predict(test_x)
```

Replace `1` with the version number you want.

---

## Notes / Gotchas

- **Every run adds a new version.** Re-running the script registers fresh versions of all six registered models, so the registry grows quickly. Delete old versions in the UI, or with `MlflowClient.delete_model_version`.
- **Models are registered before they are validated.** `register_model` runs ahead of `mlflow.evaluate`, so a model that fails the threshold still gets a registry version. The `meets_validation_threshold` tag on the source run is the only signal. Move the `register_model` calls into the pass branch to register only models that pass.
- **No stages or aliases are set.** Versions are registered with no alias, so nothing marks which one is the "champion". See `project/mlflow-client` for an alias example.
- **Hard-coded Python 3.10 in the model's Conda env.** `main.py` builds `conda_env` with `python=3.10`, while the project requires 3.13+. Change it if you plan to serve a model from its Conda env.
- **`alpha` and `l1_ratio` are zipped, not combined.** 4 alphas and 4 ratios give 4 runs, not 16. Switch to `itertools.product` for a full grid.
- **Baseline pickle isn't cleaned up.** `main.py` deletes the temporary `sklearn_model_*.pkl` but leaves `baseline_model_<model>.pkl` in the project root.
- **Dataset is re-downloaded on every run** and overwrites the CSVs in `data/`.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default unless `MLFLOW_TRACKING_URI` is set.
