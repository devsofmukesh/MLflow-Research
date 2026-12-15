# MLflow Client, Model Registry and Projects

An end-to-end MLflow example with two halves:

1. **`main.py`**: trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset against a `DummyRegressor` baseline, logs each as a custom PyFunc model, registers it in the **Model Registry**, evaluates it with `mlflow.evaluate`, and **validates it against the baseline** using metric thresholds.
2. **`mlflow-client.py`**: a step-by-step tour of the low-level **`MlflowClient`** API: experiments, runs, tags, search, registered models, model versions, stages, aliases, rename, delete and restore.

The training pipeline is packaged as an **MLflow Project** (`MLproject`), so it can be launched with `mlflow run` or driven model by model from `run.py`.

---

## How the Workflow Works

### Training and validation (`main.py`)

```mermaid
flowchart LR
    A["Load CSV<br/>split 75/25<br/>save to data/"] --> D

    subgraph EXP["Per experiment: Ridge, Lasso, ElasticNet"]
        direction LR
        D["set_experiment"] --> E

        subgraph RUN["Per (alpha, l1_ratio) pair = one run"]
            direction LR
            E["Fit baseline<br/>+ tuned model"] --> F["pyfunc.log_model<br/>both models"]
            F --> G["register_model<br/>Model Registry"]
            G --> H["mlflow.evaluate<br/>baseline + candidate"]
            H --> I{"validate vs<br/>baseline<br/>thresholds"}
            I -->|pass| J["tag: meets_validation_<br/>threshold = True"]
            I -->|fail| K["tag: meets_validation_<br/>threshold = False"]
        end
    end

    J --> L["save_model<br/>models/&lt;name&gt;/&lt;timestamp&gt;"]
    K --> L
    L -->|next pair / experiment| E
    L -->|all done| M(["Compare in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef decision fill:#d97706,stroke:#92400e,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A data
    class E model
    class D,F,G,H,J,K,L mlflow
    class I decision
    class M done
```

1. **Load and split**: downloads the wine-quality CSV, splits it 75/25 (`random_state=42`) and saves the full, train and test CSVs under `data/`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so 3 values of each give 3 runs per experiment.
4. **Train a baseline and a candidate**: a `DummyRegressor(strategy="mean")` and the tuned linear model, each scored on the test set (RMSE / MAE / R²).
5. **Log and register**: both models are wrapped in `SklearnWrapper`, logged with `mlflow.pyfunc.log_model`, and registered as `baseline_<model>_model-api` and `sklearn_<model>_model-api`.
6. **Evaluate**: `mlflow.evaluate` scores the baseline and the candidate on the test set. The candidate also gets two custom metrics (`squared_difference_plus_one`, `sum_on_targets_divided_by_two`) and a predicted-vs-actual scatter plot artifact.
7. **Validate**: `mlflow.validate_evaluation_results` checks `mean_squared_error` against a `MetricThreshold` (absolute threshold `0.6`, minimum absolute change `0.01`, minimum relative change `0.05` versus the baseline). The run is tagged `meets_validation_threshold` = `True` or `False`, and a failure is logged as a warning rather than stopping the script.
8. **Persist locally**: a standard sklearn-flavour copy is saved to `models/<Model>_<alpha>[_<l1_ratio>]/<timestamp>/`.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Params and training metrics (model logging, signatures and input examples are disabled) |
| `mlflow.pyfunc.log_model` | `baseline_sklearn_mlflow_pyfunc` and `sklearn_mlflow_pyfunc`, each with its pickled estimator, Conda env, signature and input example |
| `mlflow.register_model` | Two registry entries per model type, one for the baseline and one for the candidate |
| `mlflow.evaluate` | Built-in regression metrics, two custom metrics, and a scatter-plot artifact |
| `mlflow.enable_system_metrics_logging()` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, `meets_validation_threshold`, `execution_time` |
| `mlflow.log_artifact` | `source/main.py`, `coefficients/`, `predictions/`, and the three `dataset/` CSVs |

### MLflow client tour (`mlflow-client.py`)

```mermaid
flowchart LR
    A["create_experiment<br/>get / set tags<br/>search"] --> B["create_run<br/>log param, metrics,<br/>placeholder artifact"]
    B --> C["create_registered_model<br/>create_model_version<br/>version tags + description"]
    C --> D["transition stage → Staging<br/>get_latest_versions"]
    D --> E["set alias 'champion'<br/>get_model_version_by_alias"]
    E --> F["rename → delete<br/>→ restore experiment"]
    F --> G["get_metric_history<br/>cleanup registered model"]

    classDef exp fill:#2563eb,stroke:#1e40af,color:#fff
    classDef reg fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef life fill:#d97706,stroke:#92400e,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B exp
    class C,D,E reg
    class F life
    class G done
```

The script runs 18 numbered steps, each printed in a bordered, colour-coded log box with its elapsed time. It creates a uniquely named experiment (`mlflow-client-<timestamp>`) so reruns never collide, and finishes with a `get_or_create_experiment` helper that is safe to call repeatedly and restores soft-deleted experiments.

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
├── README.md             # Project overview, setup, and usage docs (this file)
├── main.py               # Training, registration, evaluation and validation pipeline
├── mlflow-client.py      # 18-step MlflowClient API walkthrough (needs a tracking server)
├── run.py                # Driver: runs main.py once per model in separate subprocesses
├── MLproject             # MLflow Project definition (entry point: MLFlow_Research)
├── python_env.yaml       # Python environment used by `mlflow run`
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
- **For `mlflow-client.py` only:** an MLflow tracking server running at `http://localhost:5000`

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

   `main.py` also imports `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib` and `cloudpickle`, which `pyproject.toml` doesn't list directly. If you see an import error, add them:
   ```bash
   uv add scikit-learn pandas numpy matplotlib joblib cloudpickle
   ```

4. **Start a tracking server** (needed for `mlflow-client.py`, and the cleanest way to use the Model Registry):
   ```bash
   uv run mlflow server --host 127.0.0.1 --port 5000
   ```

---

## Running the App

### Train, register and validate

```bash
uv run main.py
```

Pass your own hyperparameters as JSON lists of equal length, or run a single model:

```bash
uv run main.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
uv run main.py --model ridge
```

`--model` accepts `ridge`, `lasso` or `elasticnet`. Without it, all three run in one process.

### One subprocess per model

```bash
uv run run.py --alpha "[0.01,0.1,0.5]" --l1_ratio "[0.2,0.5,0.8]"
```

`run.py` launches `main.py --model <name>` for `ridge`, `lasso` and `elasticnet` in turn, reusing the active Python interpreter. Use it when you want process-level isolation, for example to rerun one model later.

### Through the MLflow Project

```bash
uv run mlflow run . -e MLFlow_Research --env-manager uv
```

The first `run` belongs to uv and the second to MLflow. Override the defaults with `-P alpha="[0.05,0.5]" -P l1_ratio="[0.3,0.7]"`. Use `--env-manager local` to skip creating a separate environment.

### Walk through the MLflow client API

With the tracking server from setup running:

```bash
uv run mlflow-client.py
```

### Explore the results

Open <http://127.0.0.1:5000> (or run `uv run mlflow ui`). Compare runs in each experiment, check each run's `meets_validation_threshold` tag, and browse the **Models** tab for the registered baseline and candidate models.

---

## Notes / Gotchas

- **`main.py` and `mlflow-client.py` use different tracking stores.** `mlflow-client.py` hard-codes `http://localhost:5000`, while `main.py` sets no tracking URI and uses MLflow's local default unless `MLFLOW_TRACKING_URI` is set. Export `MLFLOW_TRACKING_URI=http://localhost:5000` if you want everything in one place.
- **Hard-coded Python 3.10 in the model's Conda env.** `main.py` builds `conda_env` with `python=3.10`, while the project requires 3.13+. Change it if you plan to serve a model from its Conda env.
- **`alpha` and `l1_ratio` are zipped, not combined.** 3 alphas and 3 ratios give 3 runs, not 9. Switch to `itertools.product` for a full grid.
- **Models are registered before they are validated.** `register_model` runs ahead of `mlflow.evaluate`, so a model that fails the threshold is still in the registry. The `meets_validation_threshold` tag is the only signal.
- **Baseline pickle isn't cleaned up.** `main.py` deletes the temporary `sklearn_model_*.pkl` but leaves `baseline_model_<model>.pkl` in the project root.
- **Stages are legacy.** `mlflow-client.py` uses `transition_model_version_stage` and `get_latest_versions` (steps 10 and 11), which newer MLflow versions deprecate in favour of aliases. Step 13 shows the alias approach.
- **`mlflow-client.py` step 17 only prints a message.** It says the experiment is soft-deleted for cleanup, but the experiment was restored in step 16 and isn't deleted again. The registered model is deleted at the end.
- **Step 3's "before" tags are stale.** The script prints `exp.tags` from before the new tag is set, so the "BEFORE" box shows the same tags as step 2.
- **Dataset is re-downloaded on every run** and overwrites the CSVs in `data/`.
- **`main.py` ends the parent run created by `mlflow run`**, so each model run is a top-level run in its experiment rather than a child of the project run.
