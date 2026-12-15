# MLflow Multirun Flow

An example of organising **many MLflow runs across several models**. It trains **Ridge**, **Lasso** and **ElasticNet** regressors on the Red Wine Quality dataset, gives each model type its own **experiment**, and sweeps regularisation hyperparameters so that every `(alpha, l1_ratio)` pair becomes a separate **run**. The result is a set of experiments you can open side by side in the MLflow UI and compare.

Everything is logged by hand with `mlflow.log_params`, `mlflow.log_metrics` and `mlflow.sklearn.log_model`, with no autologging, so you can see exactly what each call records. This builds on the single-run example in `project/mlflow-basics`.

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
            E["Fit model<br/>RMSE / MAE / R²"] --> F["log_params<br/>log_metrics<br/>log_input"]
            F --> G["log_artifact<br/>+ sklearn.log_model"]
            G --> H["execution_time<br/>tag"]
        end
    end

    H -->|next pair / experiment| E
    H -->|all done| I(["Compare runs in<br/>MLflow UI"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B data
    class E model
    class D,F,G,H mlflow
    class I done
```

1. **Load and split**: downloads the wine-quality CSV (`;`-separated), saves it to `data/red-wine-quality.csv`, and splits it 75/25 with `random_state=42`. The target is `quality`.
2. **One experiment per model**: `experiment_ridge`, `experiment_lasso`, `experiment_elasticnet`, so each model's runs stay grouped together.
3. **One run per hyperparameter pair**: `alpha` and `l1_ratio` are **zipped**, so the defaults give 4 runs per experiment, 12 in total. `l1_ratio` is only used by ElasticNet.
4. **Fit and evaluate**: train the model, compute RMSE / MAE / R², infer the model signature, and write coefficients and predictions to CSV.
5. **Log to MLflow**: parameters, metrics, the training dataset, artifacts and the model (see below).
6. **Report**: print bordered result boxes, including the previous run in the same experiment (looked up with `MlflowClient.search_runs`), and tag the run with its execution time.

**What gets tracked**

| API | What is logged |
|---|---|
| `mlflow.log_params` | `model`, `alpha`, `l1_ratio` (ElasticNet only), `random_state`, row counts, feature count, and Python / scikit-learn / NumPy / pandas versions |
| `mlflow.log_metrics` | `rmse`, `mae`, `r2` |
| `mlflow.log_input` | Training dataset (`wine-quality-train`) for lineage |
| `mlflow.log_artifact` | `source/main.py`, `model/coefficients_*.csv`, `predictions/predictions_*.csv`, `dataset/red-wine-quality.csv` |
| `mlflow.sklearn.log_model` | The fitted model, named after its type (`ridge`, `lasso`, `elasticnet`), saved in `skops` format with a signature and an input example |
| `mlflow.enable_system_metrics_logging` | CPU / memory usage during the run |
| Run tags | `model`, `dataset`, `framework`, `author`, `stage`, plus `execution_time` |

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
├── main.py                     # Entire pipeline: train, evaluate, log to MLflow
├── pyproject.toml              # Project metadata + dependencies (uv-managed)
├── requirements.txt            # Plain pip-installable dependency list (alt. to uv)
├── uv.lock                     # Locked dependency versions
├── .python-version             # Pinned Python version
├── data/
│   └── red-wine-quality.csv    # Local copy of the dataset (written by main.py)
├── coefficients/               # Per-run model coefficients (CSV, sorted by |coefficient|)
├── predictions/                # Per-run actual vs. predicted values on the test set (CSV)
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

Open <http://127.0.0.1:5000>, then:
- Pick an experiment to see all of that model's runs in a table.
- Select runs and click **Compare** to view parameters and RMSE / MAE / R² side by side.
- Search across experiments with a filter such as `tags.model = "Ridge"` or `metrics.rmse < 0.7`.

### Load a logged model

```python
import mlflow

model = mlflow.sklearn.load_model("runs:/<run_id>/ridge")
```

Use `ridge`, `lasso` or `elasticnet` as the model name, matching the run's experiment.

---

## Notes / Gotchas

- **`alpha` and `l1_ratio` are zipped, not combined.** 4 alphas and 4 ratios produce 4 runs, not 16. Switch to `itertools.product` for a full grid.
- **Re-running adds more runs.** MLflow never overwrites, so running the script twice leaves 8 runs per experiment. Use a fresh experiment name or delete old runs to keep comparisons clean.
- **`coefficients/` and `predictions/` are overwritten** when you re-run with the same hyperparameters, though MLflow keeps its own copy per run.
- **The model is saved with `skops`**, not pickle. Loading it may ask you to trust specific types, which is the safer behaviour `skops` is designed for.
- **Every run is tied to `main.py`.** The script logs itself as `source/main.py`, so each run keeps the exact code that produced it.
- **Dataset is re-downloaded on every run** and overwrites `data/red-wine-quality.csv`. The `data/` folder must already exist, or the save step fails.
- **`mlflow.db` and `mlruns/` are committed** as a sample of tracked results. Add them to `.gitignore` if you'd rather not version them.
- **Tracking URI.** `main.py` does not call `mlflow.set_tracking_uri`, so MLflow uses its local default. If the UI shows no runs, point it at the right store with `--backend-store-uri`.
