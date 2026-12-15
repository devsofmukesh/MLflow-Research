# Regression Baseline

A plain **ElasticNet regression** on the Red Wine Quality dataset, with **no experiment tracking yet**. This is the starting point of the MLflow series: a single script that trains a model, scores it, and prints the result. Later branches add MLflow logging on top of it, so running this one first shows what MLflow is replacing.

Today every run is forgotten once the terminal closes. The only record of a result is what you copy from the console, and nothing links it to the hyperparameters or code that produced it.

---

## How the Workflow Works

The whole script is `main.py`.

```mermaid
flowchart LR
    A["Load CSV from URL<br/>save to data/"] --> B["Train/test split<br/>75% / 25%"]
    B --> C["Fit ElasticNet<br/>alpha, l1_ratio"]
    C --> D["Predict on test set<br/>RMSE / MAE / R²"]
    D --> E(["Print results<br/>in a bordered box"])

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B data
    class C,D model
    class E done
```

1. **Load data**: downloads the wine-quality CSV (`;`-separated) and saves a local copy to `data/red-wine-quality.csv`.
2. **Split**: `train_test_split` with the default 75/25 ratio. The target is `quality`.
3. **Train**: fit `ElasticNet(alpha, l1_ratio, random_state=42)` on the training features.
4. **Evaluate**: predict on the test set and compute RMSE, MAE and R².
5. **Report**: print the hyperparameters and metrics in an ASCII box.

---

## Model and Hyperparameters

| Parameter | Flag | Default | Meaning |
|---|---|---|---|
| `alpha` | `--alpha` | `0.5` | Overall regularisation strength |
| `l1_ratio` | `--l1_ratio` | `0.5` | Mix between L1 (Lasso, `1.0`) and L2 (Ridge, `0.0`) penalties |

**Metrics:** RMSE (lower is better), MAE (lower is better), R² (closer to 1.0 is better).

**Dataset:** [Red Wine Quality](https://raw.githubusercontent.com/myuser114/wine-dataset/refs/heads/main/winequality.csv). Eleven physicochemical features (acidity, sugar, chlorides, sulphates, alcohol, …) are used to predict a `quality` score.

---

## Project Structure

```
.
├── README.md                   # Project overview, setup, and usage docs (this file)
├── main.py                     # Entire script: load, split, train, evaluate, print
├── pyproject.toml              # Project metadata + dependencies (uv-managed)
├── requirements.txt            # Plain pip-installable dependency list (alt. to uv)
├── uv.lock                     # Locked dependency versions
├── .python-version             # Pinned Python version
└── data/
    └── red-wine-quality.csv    # Local copy of the dataset (written by main.py)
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

   `pyproject.toml` lists only `mlflow`, which brings in `scikit-learn`, `pandas` and `numpy` as dependencies. If you see an import error, add them explicitly:
   ```bash
   uv add scikit-learn pandas numpy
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
uv run main.py --alpha 0.1 --l1_ratio 0.8
```

Sample output:

```
+----------------------------------------------+
| ElasticNet Model Results                     |
| ──────────────────────────────────────────── |
|   alpha    : 0.5                             |
|   l1_ratio : 0.5                             |
| ──────────────────────────────────────────── |
|   RMSE     : ...   (lower is better)         |
|   MAE      : ...   (lower is better)         |
|   R2       : ...   (closer to 1.0 is better) |
+----------------------------------------------+
```

---

## Notes / Gotchas

- **No MLflow code in this branch.** Despite the repository name and the `mlflow` dependency, `main.py` never imports it. Nothing is tracked or saved apart from the dataset copy.
- **The split is random.** `train_test_split` has no `random_state`, so each run uses a different split and the metrics change slightly between runs, even with identical hyperparameters. The tracked branches fix the split at `random_state=42`.
- **`data/` must exist before you run.** The script saves the dataset there and doesn't create the folder. It's committed with the repo, but if you delete it, recreate it with `mkdir -p data`.
- **`format_time()` is defined but unused.** It's a helper for timing that later branches use.
- **Dataset is re-downloaded on every run** and overwrites `data/red-wine-quality.csv`.
- `requirements.txt` is a broader environment snapshot than `pyproject.toml`. Treat `pyproject.toml` / `uv.lock` as the source of truth.
