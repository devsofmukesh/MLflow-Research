# MLflow Research

A collection of small, self-contained MLflow projects, one per branch. This `main` branch is the index plus a baseline script. Each project lives on its own `project/*` branch with its own code, dependencies, and README.

The projects walk through MLflow from experiment tracking to model packaging, evaluation, the registry, and MLflow Projects. Most use scikit-learn regressors (Ridge, Lasso, ElasticNet) on the wine quality dataset, with a local tracking store.

## Table of Contents

- [Getting Started](#getting-started)
- [Learning Path](#learning-path)
  - [1. Basics](#1-basics)
  - [2. Models](#2-models)
  - [3. Projects and Applied Examples](#3-projects-and-applied-examples)
- [All Branches](#all-branches)
- [This Branch](#this-branch)
- [Conventions](#conventions)

## Getting Started

Every project is on its own branch. Clone the repository, then check out the branch you want:

```bash
git clone https://github.com/devsofmukesh/MLflow-Research.git
cd MLflow-Research
git checkout project/mlflow-basics
```

Most branches use [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
uv sync
uv run main.py
```

Then follow that branch's README. To browse runs, start the UI from the branch directory with `mlflow ui`.

## Learning Path

The links open each branch on GitHub.

### 1. Basics

| Branch | Description |
| --- | --- |
| [project/mlflow-basics](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-basics) | Core tracking API: experiments, runs, params, metrics, tags, dataset inputs, and model logging for a wine-quality ElasticNet. |
| [project/multirun-flow](https://github.com/devsofmukesh/MLflow-Research/tree/project/multirun-flow) | Multiple runs under one experiment, with params, metrics, and artifacts logged for each run so they can be compared. |
| [project/autologging](https://github.com/devsofmukesh/MLflow-Research/tree/project/autologging) | `mlflow.sklearn.autolog` with system-metrics logging, signatures, and extra artifacts. |
| [project/mlflow-client](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-client) | Programmatic access through `MlflowClient`, alongside an MLflow Project wrapper for Ridge, Lasso, and ElasticNet. |
| [project/cli-commands](https://github.com/devsofmukesh/MLflow-Research/tree/project/cli-commands) | Reference notes for the `mlflow` CLI: diagnostics, artifacts, database, and more. No code. |

### 2. Models

| Branch | Description |
| --- | --- |
| [project/mlflow-model](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-model) | Saving and logging scikit-learn models in MLflow model format, with autologging. |
| [project/custom-mlflow-model](https://github.com/devsofmukesh/MLflow-Research/tree/project/custom-mlflow-model) | Custom `pyfunc` models, logged and reloaded with `mlflow.pyfunc`. |
| [project/model-evaluation](https://github.com/devsofmukesh/MLflow-Research/tree/project/model-evaluation) | `mlflow.evaluate` with custom metrics, plots, and validation thresholds against a dummy baseline. |
| [project/model-registry](https://github.com/devsofmukesh/MLflow-Research/tree/project/model-registry) | Registers evaluated models in the MLflow Model Registry. |

### 3. Projects and Applied Examples

| Branch | Description |
| --- | --- |
| [project/mlflow-project](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-project) | MLflow Project (`MLproject`, `python_env.yaml`) that runs Ridge, Lasso, and ElasticNet with `mlflow run`. |
| [project/regression-mlflow](https://github.com/devsofmukesh/MLflow-Research/tree/project/regression-mlflow) | Plain scikit-learn regression script that is the starting point before MLflow is added. |
| [project/housing-price](https://github.com/devsofmukesh/MLflow-Research/tree/project/housing-price) | End-to-end house price pipeline: preprocessing, hyperparameter sweeps (Ridge, ElasticNet, XGBoost), training, deployment, and an MLflow Project. |

## All Branches

| Branch | Topic |
| --- | --- |
| [main](https://github.com/devsofmukesh/MLflow-Research/tree/main) | This index and a baseline ElasticNet script |
| [project/mlflow-basics](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-basics) | Tracking |
| [project/multirun-flow](https://github.com/devsofmukesh/MLflow-Research/tree/project/multirun-flow) | Tracking |
| [project/autologging](https://github.com/devsofmukesh/MLflow-Research/tree/project/autologging) | Autologging |
| [project/mlflow-client](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-client) | Client API |
| [project/cli-commands](https://github.com/devsofmukesh/MLflow-Research/tree/project/cli-commands) | CLI |
| [project/mlflow-model](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-model) | Models |
| [project/custom-mlflow-model](https://github.com/devsofmukesh/MLflow-Research/tree/project/custom-mlflow-model) | Models |
| [project/model-evaluation](https://github.com/devsofmukesh/MLflow-Research/tree/project/model-evaluation) | Evaluation |
| [project/model-registry](https://github.com/devsofmukesh/MLflow-Research/tree/project/model-registry) | Registry |
| [project/mlflow-project](https://github.com/devsofmukesh/MLflow-Research/tree/project/mlflow-project) | Projects |
| [project/regression-mlflow](https://github.com/devsofmukesh/MLflow-Research/tree/project/regression-mlflow) | Baseline |
| [project/housing-price](https://github.com/devsofmukesh/MLflow-Research/tree/project/housing-price) | Applied |

## This Branch

`main` contains `main.py`, a baseline ElasticNet regression on the wine quality dataset. It has no MLflow code and is the starting point for the project branches. It reads data from `data/` and takes `--alpha` and `--l1_ratio` arguments.

```bash
uv sync
uv run main.py --alpha 0.5 --l1_ratio 0.5
```

## Conventions

- One project per branch, named `project/<topic>`.
- Each branch is standalone, with its own `pyproject.toml`, lockfile, and README where applicable.
- `main` holds only this index and the baseline script. Add a row to the tables above whenever a new project branch is created.
