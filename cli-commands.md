# MLflow CLI Reference

Quick reference for commonly used `mlflow` CLI commands, grouped by category.

## General / Diagnostics

| Command | Description |
|---|---|
| `mlflow doctor` | Prints diagnostic info about the current MLflow environment — version, tracking URI, registry URI, active run, Python/OS info, and relevant env vars. Useful first step when debugging connection or config issues. |
| `mlflow doctor --mask-envs` | Same as above, but masks the values of environment variables (e.g. tokens, credentials) in the output — safe to share when asking for help. |

## Artifacts

| Command | Description |
|---|---|
| `mlflow artifacts list --run-id <run_id>` | Lists all artifacts logged under the given run. |
| `mlflow artifacts download --run-id <run_id> --dst-path <local_dir>` | Downloads all artifacts (or a specific artifact path, via `--artifact-path`) from a run to a local directory. |
| `mlflow artifacts log-artifacts --local-dir <local_dir> --run-id <run_id> --artifact-path <artifact_path>` | Uploads/logs the contents of a local directory as artifacts under the given run, nested under `artifact_path`. |

**Example used:**
```bash
mlflow artifacts list --run-id b18697e8c62945e6adbdef5cb1af6c21
mlflow artifacts download --run-id b18697e8c62945e6adbdef5cb1af6c21 --dst-path cli_artifact
mlflow artifacts log-artifacts --local-dir cli_artifact --run-id b18697e8c62945e6adbdef5cb1af6c21 --artifact-path cli_artifact
```

## Database

| Command | Description |
|---|---|
| `mlflow db upgrade <db_uri>` | Upgrades the schema of an MLflow backend store database to the latest version. Run this after upgrading the `mlflow` package if you use a SQL backend (SQLite, Postgres, MySQL, etc.). |

**Example used:**
```bash
mlflow db upgrade sqlite:///mlflow.db
```

## Experiments

| Command | Description |
|---|---|
| `mlflow experiments create --experiment-name <name>` | Creates a new experiment with the given name. |
| `mlflow experiments rename --experiment-id <id> --new-name <name>` | Renames an existing experiment. |
| `mlflow experiments delete --experiment-id <id>` | Soft-deletes an experiment (moves it to `deleted` lifecycle stage; recoverable). |
| `mlflow experiments restore --experiment-id <id>` | Restores a previously soft-deleted experiment. |
| `mlflow experiments search --view "all"` | Lists experiments. `--view` accepts `active_only` (default), `deleted_only`, or `all`. |
| `mlflow experiments csv --experiment-id <id> --filename <file.csv>` | Exports all runs of an experiment to a CSV file. |

**Example used:**
```bash
mlflow experiments create --experiment-name cli_experiment
mlflow experiments rename --experiment-id 26 --new-name test1
mlflow experiments delete --experiment-id 26
mlflow experiments restore --experiment-id 26
mlflow experiments search --view "all"
mlflow experiments csv --experiment-id 6 --filename test.csv
```

## Runs

| Command | Description |
|---|---|
| `mlflow runs list --experiment-id <id> --view "all"` | Lists runs under an experiment. `--view` accepts `active_only` (default), `deleted_only`, or `all`. |
| `mlflow runs describe --run-id <run_id>` | Prints full details (params, metrics, tags, status) of a single run as JSON. |
| `mlflow runs delete --run-id <run_id>` | Soft-deletes a run (recoverable). |
| `mlflow runs restore --run-id <run_id>` | Restores a previously soft-deleted run. |

**Example used:**
```bash
mlflow runs list --experiment-id 6 --view "all"
mlflow runs describe --run-id 97e72d1a3a074e97a4a59b95625cca64
mlflow runs delete --run-id <run_id>
mlflow runs restore --run-id <run_id>
```

> Note: `mlflow runs delete` and `mlflow runs restore` both require a `--run-id` value — the two commands as originally listed were missing the ID argument, so `<run_id>` is a placeholder above.

## Notes

- Soft-deleted experiments and runs aren't gone — they move to a `deleted` lifecycle stage and can be brought back with the corresponding `restore` command, until permanently purged (e.g. via `mlflow gc`).
- Most of these commands respect the `MLFLOW_TRACKING_URI` environment variable, or you can pass `--tracking-uri` explicitly on the ones that support it.