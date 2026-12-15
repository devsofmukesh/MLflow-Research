# MLflow Experiment Tracking with scikit-learn

An end-to-end **experiment-tracking** example built with [MLflow](https://mlflow.org/) and [scikit-learn](https://scikit-learn.org/). It trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset, sweeps their regularisation hyperparameters, and records everything (parameters, metrics, models, datasets, artifacts and system metrics) in MLflow so runs can be compared side by side in the MLflow UI.

Rather than hand-logging every parameter and metric, the project relies on **`mlflow.sklearn.autolog()`** for params, training metrics, model signatures, input examples and the model itself, and only adds custom logging for the extras: source code, coefficients, predictions, the dataset, and execution time.

---

## How the Workflow Works

The whole pipeline lives in `main.py` and runs in five stages.

```mermaid
flowchart LR
    A["Load CSV<br/>+ save local copy"] --> B["Train/test split<br/>75% / 25%"]
    B --> D

    subgraph EXP["Per experiment: Ridge, Lasso, ElasticNet"]
        direction LR
        D["set_experiment"] --> E

        subgraph RUN["Per (alpha, l1_ratio) pair = one run"]
            direction LR
            E["start_run<br/>+ fit (autolog)"] --> G["Predict<br/>RMSE / MAE / R²"] --> I["Log artifacts<br/>+ execution_time"]
        end
    end

    I -->|next pair| E
    I -->|next experiment| D
    I -->|all done| L(["Compare in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B data
    class D,I mlflow
    class E,G model
    class L done
```

> The diagram uses no hard-coded background or text colours for its containers, and mid-tone node fills with white text, so it stays readable in both light and dark themes.

1. **Load data**: downloads the wine-quality CSV (`;`-separated) and saves a local copy to `data/red-wine-quality.csv`.
2. **Split**: `train_test_split` with `random_state=42` (default 75/25). The target is `quality`.
3. **One MLflow experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`.
4. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped** (not a cross product), so the defaults give 4 runs per experiment, 12 in total. `l1_ratio` is only used by ElasticNet.
5. **Train, evaluate, log**: fit the model, compute RMSE / MAE / R², write coefficients and predictions to CSV, and log them as artifacts.

**What gets tracked**

| Source | What is logged |
|---|---|
| `mlflow.sklearn.autolog` | Model params, training metrics, fitted model, model signature, input example, estimator HTML |
| `mlflow.enable_system_metrics_logging()` | CPU / memory usage during the run |
| `mlflow.data` (`from_pandas`) | Training dataset (`wine-quality-train`) for lineage |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, plus `execution_time` |
| `mlflow.log_artifact` | `source/main.py`, `model/coefficients_*.csv`, `predictions/predictions_*.csv`, `dataset/red-wine-quality.csv` |

**Console output.** Each run prints bordered boxes with the experiment name/ID, the current and previous run (looked up via `MlflowClient.search_runs`), the metric summary, and the elapsed time.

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
├── README.md             # Project overview, setup, and usage docs (this file)
├── main.py               # Entire pipeline: data load, split, train, evaluate, MLflow logging
├── pyproject.toml        # Project metadata + dependencies (uv-managed)
├── requirements.txt      # Plain pip-installable dependency list (alt. to uv)
├── uv.lock               # Locked dependency versions
├── .python-version       # Pinned Python version
├── data/
│   └── red-wine-quality.csv   # Local copy of the dataset (written by main.py)
├── coefficients/         # Per-run model coefficients (CSV, sorted by |coefficient|)
├── predictions/          # Per-run actual vs. predicted values on the test set (CSV)
├── mlflow.db             # MLflow tracking store (SQLite): runs, params, metrics, tags
└── mlruns/               # MLflow artifact store, one folder per experiment
    ├── 1/                #   experiment_ridge
    ├── 2/                #   experiment_lasso
    └── 3/                #   experiment_elasticnet
```

Each experiment folder contains one directory per run (`artifacts/` with the dataset, source, coefficients, predictions, estimator HTML) and a `models/` directory with the autologged models (`MLmodel`, `conda.yaml`, `python_env.yaml`, `requirements.txt`, input/serving examples, and the serialized model).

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

Override the hyperparameter sweep. Values are paired by position, and the shorter list determines the number of runs:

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

Open <http://127.0.0.1:5000>, pick an experiment, select several runs and click **Compare** to view parameters, RMSE/MAE/R², system metrics, and artifacts side by side.

---

## Notes / Gotchas

- **`alpha` and `l1_ratio` are zipped, not combined.** `zip()` pairs them by position, so 4 alphas and 4 ratios produce 4 runs, not 16. Switch to `itertools.product` if you want a full grid.
- **Every run is tied to `main.py`.** The script logs itself as `source/main.py`, so each run keeps the exact code that produced it.
- **Dataset is re-downloaded on every run** and overwrites `data/red-wine-quality.csv`.
- **`coefficients/` and `predictions/` are overwritten** if you re-run with the same hyperparameters (filenames are keyed on model and hyperparameters), though MLflow keeps its own copy per run.
- **`mlflow.db` and `mlruns/` are committed** as a sample of tracked results. Add them to `.gitignore` if you'd rather not version your tracking data.
- **Artifact tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default. If the UI shows no runs, point it at the right store with `--backend-store-uri`.
- `requirements.txt` is a broader environment snapshot than `pyproject.toml`. Treat `pyproject.toml` / `uv.lock` as the source of truth.
