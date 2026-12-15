# Model Evaluation and Validation with MLflow

An example of **evaluating and validating models against a baseline** with MLflow. It trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset alongside a `DummyRegressor` baseline, logs each as a custom PyFunc model, scores both with `mlflow.evaluate`, and then uses **metric thresholds** to decide whether the tuned model is good enough. The verdict is stored on each run as a tag, so you can filter for passing models in the MLflow UI.

Parameters and training metrics come from `mlflow.sklearn.autolog()` (with model logging switched off). The models themselves are logged by hand as PyFunc models so they can be evaluated by URI.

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
            F --> G["mlflow.evaluate<br/>both on test set"]
            G --> H{"validate vs<br/>baseline<br/>thresholds"}
            H -->|pass| I["tag: meets_validation_<br/>threshold = True"]
            H -->|fail| J["tag: meets_validation_<br/>threshold = False"]
        end
    end

    I --> K["save_model<br/>models/&lt;name&gt;/&lt;timestamp&gt;"]
    J --> K
    K -->|next pair / experiment| E
    K -->|all done| L(["Compare in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef decision fill:#d97706,stroke:#92400e,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A data
    class E model
    class D,F,G,I,J,K mlflow
    class H decision
    class L done
```

1. **Load and split**: downloads the wine-quality CSV, splits it 75/25 (`random_state=42`) and saves the full, train and test CSVs under `data/`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so the defaults give 4 runs per experiment, 12 in total.
4. **Train two models**: a `DummyRegressor(strategy="mean")` baseline and the tuned linear model. Both are scored on the test set (RMSE / MAE / R²) and printed in bordered result boxes.
5. **Log as PyFunc**: each model is pickled with `joblib` and logged with `mlflow.pyfunc.log_model` through a custom `SklearnWrapper`, with a Conda env, signature and input example. They land under `baseline_sklearn_mlflow_pyfunc` and `sklearn_mlflow_pyfunc`.
6. **Evaluate**: `mlflow.evaluate` scores the baseline and the candidate on the test set as a regressor. The candidate also gets two custom metrics (`squared_difference_plus_one` and `sum_on_targets_divided_by_two`) and a custom predicted-vs-actual scatter plot artifact.
7. **Validate**: `mlflow.validate_evaluation_results` compares the candidate with the baseline. The run is tagged `meets_validation_threshold` = `True` or `False`, and a failure is logged as a warning rather than stopping the script.
8. **Save locally**: a standard sklearn-flavour copy goes to `models/<Model>_<alpha>[_<l1_ratio>]/<timestamp>/`.

### The validation rule

```python
thresholds = {
    "mean_squared_error": MetricThreshold(
        threshold=0.6,             # MSE must be at most 0.6
        min_absolute_change=0.01,  # and beat the baseline by at least 0.01
        min_relative_change=0.05,  # and by at least 5%
        greater_is_better=False,   # lower MSE is better
    )
}
```

A model passes only if it meets **all three** conditions. A pass or fail prints a summary box with the candidate value, baseline value and threshold.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Params and training metrics (model logging, signatures and input examples disabled) |
| `mlflow.pyfunc.log_model` | `baseline_sklearn_mlflow_pyfunc` and `sklearn_mlflow_pyfunc`, each with its pickled estimator, Conda env, signature and input example |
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

---

## Project Structure

```
.
├── README.md             # Project overview, setup, and usage docs (this file)
├── main.py               # Pipeline: train, log, evaluate, validate, save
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

### Explore the results in the MLflow UI

```bash
uv run mlflow ui
```

Open <http://127.0.0.1:5000>, pick an experiment, and filter runs with `tags.meets_validation_threshold = "True"` to see only the models that beat the baseline. Open a run to see the evaluation metrics and the predicted-vs-actual scatter plot under **Artifacts**.

---

## Notes / Gotchas

- **Failing the threshold doesn't stop anything.** A failed validation sets the tag to `False` and logs a warning. The model is still logged and saved locally, so check the tag before using a model.
- **The thresholds are hand-picked.** `0.6`, `0.01` and `0.05` are starting values, not tuned for this dataset. Check a few runs' baseline and candidate MSE, then adjust `thresholds` in `main.py` to match what "good enough" means for you.
- **Hard-coded Python 3.10 in the model's Conda env.** `main.py` builds `conda_env` with `python=3.10`, while the project requires 3.13+. Change it if you plan to serve a model from its Conda env.
- **`alpha` and `l1_ratio` are zipped, not combined.** 4 alphas and 4 ratios give 4 runs, not 16. Switch to `itertools.product` for a full grid.
- **Baseline pickle isn't cleaned up.** `main.py` deletes the temporary `sklearn_model_*.pkl` but leaves `baseline_model_<model>.pkl` in the project root.
- **The models are not registered here.** They're logged to runs only. The `project/mlflow-project` branch adds Model Registry registration.
- **Dataset is re-downloaded on every run** and overwrites the CSVs in `data/`.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default unless `MLFLOW_TRACKING_URI` is set.
