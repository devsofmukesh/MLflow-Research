# House Price Prediction with MLflow

An MLflow example that predicts house sale prices (the Kaggle **House Prices** dataset). It preprocesses the data, runs hyperparameter sweeps with scikit-learn models, tracks every run in MLflow, and includes scripts to **deploy the model to AWS SageMaker** and call the live endpoint.

Where the other branches fit one script around a small dataset, this one splits the work into modules: data preparation, hyperparameter grids, training, MLflow Project packaging, deployment and endpoint testing.

---

## How the Workflow Works

```mermaid
flowchart LR
    A["data/train.csv<br/>data/test.csv"] --> B["data.py<br/>split, impute, one-hot encode"]
    B --> C["train.py<br/>ParameterGrid sweep"]
    P["params.py<br/>hyperparameter grids"] --> C
    U["utils.py<br/>RMSE / MAPE / R²"] --> C
    C --> D[("MLflow tracking<br/>params, metrics,<br/>datasets, model")]
    D --> E["deploy.py<br/>SageMaker endpoint"]
    E --> F["test.py<br/>invoke endpoint"]
    M["MLproject<br/>run.py"] -.->|packages and launches| C

    classDef data fill:#2563eb,stroke:#1e40af,color:#fff
    classDef model fill:#7c3aed,stroke:#5b21b6,color:#fff
    classDef mlflow fill:#0d9488,stroke:#115e59,color:#fff
    classDef deploy fill:#d97706,stroke:#92400e,color:#fff

    class A,B data
    class C,P,U model
    class D,M mlflow
    class E,F deploy
```

1. **Prepare data** (`data.py`): loads `data/train.csv` and `data/test.csv`, holds out 20% of the training rows for validation (`random_state=42`), imputes missing numeric values with `KNNImputer` and missing categorical values with the training-set mode, then one-hot encodes the categorical columns. Every transform is fitted on the training split only, to avoid leakage.
2. **Sweep and track** (`train.py`): loops over a `ParameterGrid` of ElasticNet settings, and for each combination starts an MLflow run that logs the training and validation datasets, hyperparameters, metrics (RMSE, MAPE, R²) and the fitted model, along with the project source files.
3. **Deploy** (`deploy.py`): creates a SageMaker endpoint from the logged model through the MLflow deployments client.
4. **Test** (`test.py`): sends the first 20 preprocessed test rows to the endpoint and prints the predictions.

---

## Models and Hyperparameters

Grids live in `params.py`:

| Model | Grid | Combinations | Used in `train.py` |
|---|---|---|---|
| `Ridge` | `alpha` × `fit_intercept` | 6 | Imported, not swept yet |
| `ElasticNet` | `alpha` × `l1_ratio` × `fit_intercept` | 18 | Yes |
| `XGBRegressor` | `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda` (3 values each) | 19,683 | Imported, not swept yet |

**Metrics** (`utils.py`): RMSE, MAPE and R². The target is `SalePrice`.

---

## Project Structure

```
.
├── README.md           # Project overview, setup, and usage docs (this file)
├── data.py             # Loads, splits, imputes and encodes the data (runs on import)
├── params.py           # Hyperparameter grids for Ridge, ElasticNet and XGBoost
├── train.py            # ElasticNet sweep, one MLflow run per combination
├── utils.py            # eval_metrics() and format_box() helpers
├── deploy.py           # Deploys the logged model to a SageMaker endpoint
├── test.py             # Invokes the SageMaker endpoint with sample rows
├── run.py              # Launches the MLflow Project against a tracking server
├── MLproject           # MLflow Project definition
├── python_env.yaml     # Python environment used by `mlflow run`
├── pyproject.toml      # Project metadata + dependencies (uv-managed)
├── requirements.txt    # Plain pip-installable dependency list (alt. to uv)
├── uv.lock             # Locked dependency versions
├── .python-version     # Pinned Python version
└── data/
    ├── train.csv       # 1,460 labelled houses (includes SalePrice)
    └── test.csv        # 1,459 unlabelled houses
```

---

## Prerequisites

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)**, a fast Python package manager (or plain `pip`)
- **For deployment only:** an AWS account with a SageMaker execution role, an S3 bucket, an ECR image for the model, and AWS credentials configured locally (`aws configure`)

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

   The code also imports packages that `pyproject.toml` does not list. Add them before running:
   ```bash
   uv add scikit-learn pandas numpy xgboost boto3
   ```

4. **Start an MLflow tracking server** (the default for `run.py`):
   ```bash
   uv run mlflow server --host 127.0.0.1 --port 5000
   ```

---

## Running the App

### Train and track

With the tracking server running, point MLflow at it and run the sweep:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run train.py
```

This runs 18 ElasticNet combinations, each as its own MLflow run. Open <http://127.0.0.1:5000> and use **Compare** to rank them by RMSE, MAPE or R².

### Deploy to SageMaker

1. In `deploy.py`, set `model_uri` to the logged model you want to serve, and replace the `config` values (execution role ARN, bucket, ECR image URL, region) with your own.
2. Run:
   ```bash
   uv run deploy.py
   ```

### Test the endpoint

```bash
uv run test.py
```

This sends 20 test rows to `prod-endpoint` in `us-east-1` and prints the predictions.

---

## Notes / Gotchas

- **`MLproject` and `run.py` don't match the code.** `MLproject` defines an entry point named `MLFlow_Research` that runs `main.py`, which doesn't exist on this branch, and `run.py` calls an entry point named `Training`, which `MLproject` doesn't define. Neither will work as-is. Point one entry point at `train.py` and use the same name in both files. The commands in the old README (`mlflow run . -e MLFlow_Research`) came from a different branch.
- **`train.py` only sweeps ElasticNet.** It imports `Ridge`, `XGBRegressor` and their grids but never uses them. `deploy.py` points at an `XGBRegressor` artifact, so an XGBoost sweep is probably the intended next step.
- **`data.py` runs on import.** Importing it from `train.py` or `test.py` loads, imputes and encodes the data every time, so it's slow and hard to test. Wrapping it in a function would fix both.
- **`test.py` drops the last column** (`[:, :-1]`) of the encoded test matrix before sending it. Check that this matches the feature count the deployed model expects.
- **`train.py` passes a dataset object as `input_example`.** `input_example` normally expects the data itself, such as a DataFrame or array slice, so this may log an unusable example. Try `X_train[:5].toarray()` instead.
- **`deploy.py` has AWS identifiers hard-coded** (role ARN, account ID, bucket, S3 path). Replace them with your own, and move them to environment variables or a config file before sharing the repo.
- **Deploying creates billed AWS resources.** Running `deploy.py` starts an `ml.m5.xlarge` instance that keeps costing money until you delete the endpoint.
