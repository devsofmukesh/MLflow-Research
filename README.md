# MLflow Basics: ElasticNet Experiment Tracking

A minimal, end-to-end introduction to **experiment tracking with [MLflow](https://mlflow.org/)**. It trains a single scikit-learn **ElasticNet** regressor on the Red Wine Quality dataset and manually logs everything about the run: parameters, metrics, the training dataset, source code, artifacts and the model itself, so the run can be inspected and compared in the MLflow UI.

This is the starting point for the other branches. Logging is done by hand with `mlflow.log_params`, `mlflow.log_metrics` and `mlflow.sklearn.log_model`, with no autologging, so you can see exactly what each call records.

---

## How the Workflow Works

The whole pipeline lives in `main.py` and produces one MLflow run per execution.

```mermaid
flowchart LR
    A["Load CSV from URL<br/>save to data/"] --> B["Train/test split<br/>75% / 25%"]
    B --> C["set_experiment<br/>experiment_1"]

    subgraph RUN["One MLflow run"]
        direction LR
        D["Fit ElasticNet<br/>alpha, l1_ratio"] --> E["Predict<br/>RMSE / MAE / R²"]
        E --> F["log_params<br/>log_metrics<br/>log_input"]
        F --> G["log_artifact<br/>+ log_model"]
        G --> H["execution_time<br/>tag"]
    end

    C --> D
    H --> I(["Inspect in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B data
    class D,E model
    class C,F,G,H mlflow
    class I done
```

1. **Load data**: downloads the wine-quality CSV (`;`-separated) and saves a local copy to `data/red-wine-quality.csv`.
2. **Split**: `train_test_split` with `random_state=42` (default 75/25). The target is `quality`.
3. **Set the experiment**: all runs go under `experiment_1`.
4. **Train**: fit `ElasticNet(alpha, l1_ratio, random_state=42)` and write the sorted coefficients to `coefficients.csv`.
5. **Evaluate**: predict on the test set, compute RMSE / MAE / R², and write `predictions.csv`.
6. **Log to MLflow**: parameters, metrics, the training dataset, artifacts and the model (see below).
7. **Report**: print bordered result boxes, including the previous run in the experiment (looked up with `MlflowClient.search_runs`), and tag the run with its execution time.

**What gets tracked**

| API | What is logged |
|---|---|
| `mlflow.log_params` | `alpha`, `l1_ratio`, `random_state`, row counts, feature count, and Python / scikit-learn / NumPy / pandas versions |
| `mlflow.log_metrics` | `rmse`, `mae`, `r2` |
| `mlflow.log_input` | Training dataset (`wine-quality-train`) for lineage |
| `mlflow.log_artifact` | `source/main.py`, `model/coefficients.csv`, `predictions/predictions.csv`, `dataset/red-wine-quality.csv` |
| `mlflow.sklearn.log_model` | Model `mymodel`, saved in `skops` format with a signature and an input example |
| `mlflow.enable_system_metrics_logging` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, plus `execution_time` |

---

## Model and Hyperparameters

| Parameter | Flag | Default | Meaning |
|---|---|---|---|
| `alpha` | `--alpha` | `0.8` | Overall regularisation strength |
| `l1_ratio` | `--l1_ratio` | `0.9` | Mix between L1 (Lasso, `1.0`) and L2 (Ridge, `0.0`) penalties |

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

**Dataset:** [Red Wine Quality](https://raw.githubusercontent.com/myuser114/wine-dataset/refs/heads/main/winequality.csv). Eleven physicochemical features (acidity, sugar, chlorides, sulphates, alcohol, …) are used to predict a `quality` score.

---

## Project Structure

```
.
├── README.md                  # Project overview, setup, and usage docs (this file)
├── main.py                    # Entire pipeline: load, split, train, evaluate, log to MLflow
├── pyproject.toml             # Project metadata + dependencies (uv-managed)
├── requirements.txt           # Plain pip-installable dependency list (alt. to uv)
├── uv.lock                    # Locked dependency versions
├── .python-version            # Pinned Python version
├── data/
│   └── red-wine-quality.csv   # Local copy of the dataset (written by main.py)
├── coefficients.csv           # Latest run's model coefficients, sorted by |coefficient|
├── predictions.csv            # Latest run's actual vs. predicted values on the test set
└── mlflow.db                  # MLflow tracking store (SQLite): runs, params, metrics, tags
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

Run with the default hyperparameters:

```bash
uv run main.py
```

Or set your own:

```bash
uv run main.py --alpha 0.5 --l1_ratio 0.3
```

Each execution creates a new run in `experiment_1`, so you can run it several times with different values and compare.

### Explore the results in the MLflow UI

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open <http://127.0.0.1:5000>, open `experiment_1`, select several runs and click **Compare** to view parameters, RMSE/MAE/R², system metrics and artifacts side by side.

### Load the logged model

```python
import mlflow

model = mlflow.sklearn.load_model("runs:/<run_id>/mymodel")
```

---

## Notes / Gotchas

- **`coefficients.csv` and `predictions.csv` are overwritten on every run.** MLflow keeps its own copy per run under each run's artifacts, so use those when comparing runs.
- **The dataset is re-downloaded on every run** and overwrites `data/red-wine-quality.csv`. The `data/` folder must already exist, or the save step fails.
- **The model is saved with `skops`**, not pickle. Loading it may ask you to trust specific types, which is the safer behaviour `skops` is designed for.
- **Every run is tied to `main.py`.** The script logs itself as `source/main.py`, so each run keeps the exact code that produced it.
- **`mlflow.db` is committed** as a sample of tracked results. Add it to `.gitignore` if you'd rather not version your tracking data.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default. If the UI shows no runs, point it at the right store with `--backend-store-uri`.
- `requirements.txt` is a broader environment snapshot than `pyproject.toml`. Treat `pyproject.toml` / `uv.lock` as the source of truth.
