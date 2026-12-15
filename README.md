# MLflow CLI Commands

A hands-on quick reference for the **`mlflow` command line interface**, covering diagnostics, artifacts, backend database upgrades, experiments and runs. Every command is listed with what it does and a real example, so you can manage MLflow tracking data from the terminal without writing Python.

The full reference lives in [cli-commands.md](cli-commands.md). This README gives the overview and shows how to try the commands out.

---

## What's Covered

| Category | Commands | What you can do |
|---|---|---|
| **General / Diagnostics** | `mlflow doctor` | Inspect the MLflow environment (version, tracking/registry URI, Python/OS info) and mask secrets before sharing the output |
| **Artifacts** | `mlflow artifacts list` / `download` / `log-artifacts` | Browse, download and upload the artifacts of a run |
| **Database** | `mlflow db upgrade` | Upgrade the schema of a SQL backend store after upgrading MLflow |
| **Experiments** | `mlflow experiments create` / `rename` / `delete` / `restore` / `search` / `csv` | Manage the experiment lifecycle and export runs to CSV |
| **Runs** | `mlflow runs list` / `describe` / `delete` / `restore` | Inspect, soft-delete and restore individual runs |

---

## How the Workflow Works

A typical session moves from checking the environment, to managing experiments, to working with the runs and artifacts inside them.

```mermaid
flowchart LR
    A["mlflow doctor<br/>check environment"] --> B["mlflow db upgrade<br/>migrate SQL store"]
    B --> C["experiments<br/>create / rename / search"]
    C --> D["runs<br/>list / describe"]
    D --> E["artifacts<br/>list / download / log"]
    C -->|export| F[("CSV file")]
    C -->|delete| G["Soft-deleted"]
    D -->|delete| G
    G -->|restore| C
    G -.->|mlflow gc| H(["Permanently purged"])

    classDef setup fill:#2563eb,stroke:#1e40af,color:#fff
    classDef core fill:#0d9488,stroke:#115e59,color:#fff
    classDef warn fill:#d97706,stroke:#92400e,color:#fff
    classDef done fill:#16a34a,stroke:#166534,color:#fff

    class A,B setup
    class C,D,E core
    class G warn
    class F,H done
```

Deleting an experiment or run is a **soft delete**: it moves to the `deleted` lifecycle stage and can be brought back with the matching `restore` command until it is permanently purged with `mlflow gc`.

---

## Project Structure

```
.
├── README.md          # Project overview and usage (this file)
├── cli-commands.md    # Full CLI reference: commands, descriptions, and examples
└── .gitignore         # Python / tooling ignore rules
```

---

## Prerequisites

- **Python 3.10+**
- **[uv](https://docs.astral.sh/uv/)** (or `pip`) to install MLflow
- An MLflow tracking store, either the local default or a SQL backend such as SQLite

---

## Setup

1. **Install MLflow**:
   ```bash
   uv pip install mlflow
   # or: pip install mlflow
   ```

2. **Verify the install**:
   ```bash
   mlflow doctor
   ```

3. **Point the CLI at your tracking store** (optional). Most commands honour the `MLFLOW_TRACKING_URI` environment variable:
   ```bash
   export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
   ```

---

## Quick Start

```bash
# Environment check, with secrets masked so it is safe to share
mlflow doctor --mask-envs

# Upgrade a SQL backend store after upgrading MLflow
mlflow db upgrade sqlite:///mlflow.db

# Experiments
mlflow experiments create --experiment-name cli_experiment
mlflow experiments search --view all
mlflow experiments csv --experiment-id <id> --filename runs.csv

# Runs
mlflow runs list --experiment-id <id> --view all
mlflow runs describe --run-id <run_id>

# Artifacts
mlflow artifacts list --run-id <run_id>
mlflow artifacts download --run-id <run_id> --dst-path cli_artifact
```

Replace `<id>` and `<run_id>` with values from your own tracking store. The `--view` option accepts `active_only` (default), `deleted_only` or `all`.

---

## Notes / Gotchas

- `mlflow runs delete` and `mlflow runs restore` both require `--run-id`. In [cli-commands.md](cli-commands.md) the ID is shown as a `<run_id>` placeholder.
- IDs in the examples (experiment `26`, run `b18697e8…`) come from the author's local store and won't exist in yours.
- After upgrading the `mlflow` package, run `mlflow db upgrade <db_uri>` before using a SQL backend again.
- Use `mlflow doctor --mask-envs` when pasting diagnostics into an issue so tokens and credentials aren't leaked.
- Soft-deleted experiments and runs still occupy the store until they are purged with `mlflow gc`.
