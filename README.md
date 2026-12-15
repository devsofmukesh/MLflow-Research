# Logging and Saving scikit-learn Models with MLflow

An end-to-end example of how to **log** and **save** scikit-learn models with [MLflow](https://mlflow.org/). It trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset, sweeps their regularisation hyperparameters, and stores every fitted model twice: once **inside the MLflow run** (`mlflow.sklearn.log_model`) and once as a **standalone model folder on disk** (`mlflow.sklearn.save_model`).

Autologging (`mlflow.sklearn.autolog`) still records parameters and training metrics, but its model logging is switched **off** (`log_models=False`). The model is logged explicitly instead, so it carries a hand-built **signature** and **input example**.

---

## How the Workflow Works

The whole pipeline lives in `main.py`.

```mermaid
flowchart LR
    A["Load CSV from URL<br/>save to data/"] --> B["Train/test split<br/>75% / 25%"]
    B --> D

    subgraph EXP["Per experiment: Ridge, Lasso, ElasticNet"]
        direction LR
        D["set_experiment"] --> E

        subgraph RUN["Per (alpha, l1_ratio) pair = one run"]
            direction LR
            E["Fit model<br/>RMSE / MAE / R²"] --> F["log_artifact<br/>source, coefficients,<br/>predictions, dataset"]
            F --> G["sklearn.log_model<br/>into the run"]
            G --> H["sklearn.save_model<br/>models/&lt;name&gt;"]
        end
    end

    H -->|next pair / experiment| E
    H -->|all done| L(["Compare in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B data
    class E model
    class D,F,G,H mlflow
    class L done
```

1. **Load and split**: downloads the wine-quality CSV (`;`-separated), saves it to `data/red-wine-quality.csv`, and splits it 75/25 with `random_state=42`. The target is `quality`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so the defaults give 4 runs per experiment, 12 in total. `l1_ratio` is only used by ElasticNet.
4. **Fit and evaluate**: train the model, compute RMSE / MAE / R², infer the model **signature**, and write coefficients and predictions to CSV.
5. **Log to MLflow**: attach the source code, coefficients, predictions and dataset as artifacts, then call `mlflow.sklearn.log_model` with the signature and a five-row input example.
6. **Save locally**: call `mlflow.sklearn.save_model` to write the same model to `models/<Model>_<alpha>[_<l1_ratio>]/`.

### `log_model` vs `save_model`

| | `mlflow.sklearn.log_model` | `mlflow.sklearn.save_model` |
|---|---|---|
| Destination | The MLflow run's artifact store (`runs:/<run_id>/model`) | A plain folder on disk (`models/...`) |
| Needs an active run | Yes | No |
| Shows in the MLflow UI | Yes, under the run's **Artifacts** | No |
| Typical use | Tracking, comparison, registering the model | Shipping or loading the model without a tracking server |

Both write the same model package: `MLmodel`, `model.pkl`, `conda.yaml`, `python_env.yaml`, `requirements.txt`, `input_example.json` and `serving_input_example.json`.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Model params and training metrics (model logging disabled) |
| `mlflow.sklearn.log_model` | The fitted model, its signature and an input example, under `model/` |
| `mlflow.enable_system_metrics_logging()` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, plus `execution_time` |
| `mlflow.log_artifact` | `source/main.py`, `coefficients/`, `predictions/` and `dataset/red-wine-quality.csv` |

---

## Models and Hyperparameters

| Model | Experiment | Hyperparameters swept |
|---|---|---|
| `Ridge` | `experiment_ridge` | `alpha` |
| `Lasso` | `experiment_lasso` | `alpha` |
| `ElasticNet` | `experiment_elasticnet` | `alpha`, `l1_ratio` |

Defaults: `alpha = [0.01, 0.1, 0.5, 1.0]`, `l1_ratio = [0.2, 0.5, 0.8, 0.9]`, paired by position.

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

**Dataset:** [Red Wine Quality](https://raw.githubusercontent.com/myuser114/wine-dataset/refs/heads/main/winequality.csv). Eleven physicochemical features (acidity, sugar, chlorides, sulphates, alcohol, …) are used to predict a `quality` score.

---

## Project Structure

```
.
├── README.md                   # Project overview, setup, and usage docs (this file)
├── main.py                     # Entire pipeline: train, evaluate, log and save models
├── pyproject.toml              # Project metadata + dependencies (uv-managed)
├── requirements.txt            # Plain pip-installable dependency list (alt. to uv)
├── uv.lock                     # Locked dependency versions
├── .python-version             # Pinned Python version
├── data/
│   └── red-wine-quality.csv    # Local copy of the dataset (written by main.py)
├── coefficients/               # Per-run model coefficients (CSV, sorted by |coefficient|)
├── predictions/                # Per-run actual vs. predicted values on the test set (CSV)
├── models/                     # Locally saved models, one folder per run
│   └── Ridge_0.01/             # MLmodel, model.pkl, conda.yaml, python_env.yaml,
│                               # requirements.txt, input_example.json, serving_input_example.json
├── mlflow.db                   # MLflow tracking store (SQLite): runs, params, metrics, tags
└── mlruns/                     # MLflow artifact store, one folder per experiment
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

   Starting from scratch without a `pyproject.toml`? Initialise one and add the core dependencies:
   ```bash
   uv init
   uv add mlflow psutil skops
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

Open <http://127.0.0.1:5000>, pick an experiment, and open a run to see the `model` folder under **Artifacts**. Select several runs and click **Compare** to rank them by RMSE, MAE or R².

### Load a model

From a run's logged copy:

```python
import mlflow

model = mlflow.sklearn.load_model("runs:/<run_id>/model")
```

Or from the folder saved on disk, with no tracking server needed:

```python
model = mlflow.sklearn.load_model("models/Ridge_0.01")
predictions = model.predict(test_x)
```

---

## Notes / Gotchas

- **`alpha` and `l1_ratio` are zipped, not combined.** 4 alphas and 4 ratios produce 4 runs, not 16. Switch to `itertools.product` for a full grid.
- **`save_model` fails if the target folder already exists.** The path is built from the model name and hyperparameters only, so running the script a second time with the same values raises an error. Delete `models/` first, or add a timestamp to the path.
- **Models are stored twice** (in `mlruns/` and in `models/`), which doubles the disk use. Keep only the one you need.
- **Every run is tied to `main.py`.** The script logs itself as `source/main.py`, so each run keeps the exact code that produced it.
- **Dataset is re-downloaded on every run** and overwrites `data/red-wine-quality.csv`.
- **`coefficients/` and `predictions/` are overwritten** when you re-run with the same hyperparameters, though MLflow keeps its own copy per run.
- **`mlflow.db`, `mlruns/` and `models/` are committed** as a sample of tracked results. Add them to `.gitignore` if you'd rather not version them.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default. If the UI shows no runs, point it at the right store with `--backend-store-uri`.
