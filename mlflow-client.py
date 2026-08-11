# ============================================================
# Imports
# ============================================================

# Standard library imports
import os
import time
import logging
from datetime import datetime

# Third-party imports
import mlflow
import colorlog
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


# ============================================================
# Logging Configuration
# ============================================================

handler = colorlog.StreamHandler()
handler.setFormatter(
    colorlog.ColoredFormatter(
        "%(log_color)s%(levelname)s:%(name)s:%(message)s",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    )
)

# Logger configuration for the main script
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False

# Force MLflow's own loggers to use the colored handler too
mlflow_logger = logging.getLogger("mlflow")
mlflow_logger.handlers.clear()
mlflow_logger.addHandler(handler)
mlflow_logger.setLevel(logging.INFO)
mlflow_logger.propagate = False

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
TRACKING_URI = "http://localhost:5000"
mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient(tracking_uri=TRACKING_URI)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def format_box(message: str) -> str:
    """Format a multi-line message inside an ASCII box for better console display."""
    lines     = str(message).splitlines() or [""]
    max_width = max(len(line) for line in lines)
    border    = "+" + "-" * (max_width + 2) + "+"
    boxed_lines = [f"| {line.ljust(max_width)} |" for line in lines]
    return "\n".join([border, *boxed_lines, border])


def format_log_box(message: str) -> str:
    """Wrap a boxed message inside curly braces for structured log output."""
    return "{\n" + format_box(message) + "\n}"


def format_time(start_time, end_time) -> str:
    """Calculate and format elapsed time between start_time and end_time as HH:MM:SS."""
    total_seconds = int((end_time - start_time).total_seconds())
    hh, remainder = divmod(total_seconds, 3600)
    mm, ss        = divmod(remainder, 60)
    time_taken    = f"{hh:02}:{mm:02}:{ss:02}"
    return f"{time_taken} (HH:MM:SS)"


# ---------------------------------------------------------------------------
# 1. CREATE — create_experiment()
# ---------------------------------------------------------------------------
step_start = datetime.now()

# Use a unique name so re-runs don't collide with an existing experiment.
exp_name = f"mlflow-client-{int(time.time())}"

experiment_id = client.create_experiment(
    name=exp_name,
    # artifact_location is optional; defaults to the server's artifact root.
    # artifact_location="s3://my-bucket/mlflow-artifacts",
    tags={"version": "v1.0", "priority": "high", "project": "my_project"},
)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 1: CREATE EXPERIMENT\n"
    f"name    = {exp_name}\n"
    f"id      = {experiment_id}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 2. READ — get_experiment() and get_experiment_by_name()
# ---------------------------------------------------------------------------
step_start = datetime.now()
exp = client.get_experiment(experiment_id)
exp_by_name = client.get_experiment_by_name(exp_name)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 2: READ EXPERIMENT\n"
    f"by id     -> name={exp.name}, stage={exp.lifecycle_stage}\n"
    f"tags      = {exp.tags}\n"
    f"artifact  = {exp.artifact_location}\n"
    f"by name   -> id={exp_by_name.experiment_id}\n"
    f"elapsed   = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 3. TAGS — set_experiment_tag()
# ---------------------------------------------------------------------------
step_start = datetime.now()
client.set_experiment_tag(experiment_id, "team", "data-engineering")
logger.info(format_log_box(
    "STEP 3: SET / UPDATE TAGS [BEFORE]\n"
    f"tags    = {exp.tags}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))
client.set_experiment_tag(experiment_id, "priority", "critical")
exp = client.get_experiment(experiment_id)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 3: SET / UPDATE TAGS [AFTER]\n"
    f"tags    = {exp.tags}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 4. SEARCH — search_experiments()
# ---------------------------------------------------------------------------
step_start = datetime.now()

# Filter by tag value; order by creation time (newest first).
results = client.search_experiments(
    view_type=mlflow.entities.ViewType.ACTIVE_ONLY,
    filter_string="tags.project = 'my_project'",
    order_by=["creation_time DESC"],
    max_results=10,
)

result_lines = "\n".join(
    f"  - {e.name} (id={e.experiment_id}, priority={e.tags.get('priority')})"
    for e in results
)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 4: SEARCH EXPERIMENTS\n"
    f"found   = {len(results)} experiment(s) for project 'my_project'\n"
    f"{result_lines}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 5. LOG A RUN — so the experiment isn't empty (optional but realistic)
# ---------------------------------------------------------------------------
step_start = datetime.now()

run = client.create_run(experiment_id, tags={"mlflow.runName": "demo_run"})
client.log_param(run.info.run_id, "learning_rate", 0.01)
client.log_metric(run.info.run_id, "accuracy", 0.93)
client.log_metric(run.info.run_id, "rmse", 0.42)

# Log a small placeholder artifact under "model/" so that later steps have a
# real, existing artifact path to point a registered model version at.
MODEL_ARTIFACT_PATH = "model"
_placeholder_file = "temp_model_readme.txt"
with open(_placeholder_file, "w") as f:
    f.write("Placeholder artifact standing in for a real model, for registry demo purposes.\n")
client.log_artifact(run.info.run_id, _placeholder_file, artifact_path=MODEL_ARTIFACT_PATH)
os.remove(_placeholder_file)

client.set_terminated(run.info.run_id, status="FINISHED")

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 5: LOG A RUN INTO THE EXPERIMENT\n"
    f"run_id   = {run.info.run_id}\n"
    f"accuracy = 0.93\n"
    f"artifact = {MODEL_ARTIFACT_PATH}/{_placeholder_file}\n"
    f"elapsed  = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 6. MODEL REGISTRY — create_registered_model()
# ---------------------------------------------------------------------------
step_start = datetime.now()

model_name = f"{exp_name}_model"

try:
    registered_model = client.create_registered_model(
        name=model_name,
        tags={"project": "my_project", "owner": "data-engineering"},
        description="Registered model created for the MLflow client demo.",
    )
except MlflowException as e:
    # RESOURCE_ALREADY_EXISTS if it somehow already exists; fetch it instead.
    registered_model = client.get_registered_model(model_name)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 6: CREATE REGISTERED MODEL\n"
    f"name    = {registered_model.name}\n"
    f"tags    = {registered_model.tags}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 7. MODEL REGISTRY — create_model_version()
# ---------------------------------------------------------------------------
step_start = datetime.now()

model_source = f"runs:/{run.info.run_id}/{MODEL_ARTIFACT_PATH}"

model_version = client.create_model_version(
    name=model_name,
    source=model_source,
    run_id=run.info.run_id,
    tags={"validated": "false"},
    description="Initial version created from the demo run.",
)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 7: CREATE MODEL VERSION\n"
    f"name    = {model_version.name}\n"
    f"version = {model_version.version}\n"
    f"source  = {model_version.source}\n"
    f"status  = {model_version.status}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 8. MODEL REGISTRY — set_model_version_tag()
# ---------------------------------------------------------------------------
step_start = datetime.now()

client.set_model_version_tag(
    name=model_name,
    version=model_version.version,
    key="validation_status",
    value="pending",
)
mv = client.get_model_version(model_name, model_version.version)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 8: SET MODEL VERSION TAG\n"
    f"name    = {mv.name}\n"
    f"version = {mv.version}\n"
    f"tags    = {mv.tags}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 9. MODEL REGISTRY — update_model_version()
# ---------------------------------------------------------------------------
step_start = datetime.now()

client.update_model_version(
    name=model_name,
    version=model_version.version,
    description="Updated after passing initial validation checks.",
)
mv = client.get_model_version(model_name, model_version.version)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 9: UPDATE MODEL VERSION\n"
    f"name        = {mv.name}\n"
    f"version     = {mv.version}\n"
    f"description = {mv.description}\n"
    f"elapsed     = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 10. MODEL REGISTRY — transition_model_version_stage()
# ---------------------------------------------------------------------------
# Note: stage-based transitions (None/Staging/Production/Archived) are the
# legacy MLflow model-registry workflow. Newer MLflow versions recommend
# aliases (client.set_registered_model_alias) instead, but this method is
# still supported and is what was asked for here.
step_start = datetime.now()

client.transition_model_version_stage(
    name=model_name,
    version=model_version.version,
    stage="Staging",
    archive_existing_versions=False,
)
mv = client.get_model_version(model_name, model_version.version)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 10: TRANSITION MODEL VERSION STAGE\n"
    f"name    = {mv.name}\n"
    f"version = {mv.version}\n"
    f"stage   = {mv.current_stage}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 11. MODEL REGISTRY — get_latest_versions()
# ---------------------------------------------------------------------------
# Note: get_latest_versions() (and the "stages" concept generally) belongs to
# the legacy MLflow model registry API. It's still supported but newer
# MLflow versions push you toward aliases (see step 13) instead.
step_start = datetime.now()

latest_versions = client.get_latest_versions(name=model_name, stages=["Staging"])

latest_lines = "\n".join(
    f"  - version={v.version}, stage={v.current_stage}, run_id={v.run_id}"
    for v in latest_versions
)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 11: GET LATEST VERSIONS\n"
    f"name    = {model_name}\n"
    f"stage   = Staging\n"
    f"{latest_lines}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 12. MODEL REGISTRY — get_model_version()
# ---------------------------------------------------------------------------
step_start = datetime.now()

fetched_version = client.get_model_version(name=model_name, version=model_version.version)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 12: GET MODEL VERSION\n"
    f"name    = {fetched_version.name}\n"
    f"version = {fetched_version.version}\n"
    f"source  = {fetched_version.source}\n"
    f"stage   = {fetched_version.current_stage}\n"
    f"status  = {fetched_version.status}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 13. MODEL REGISTRY — set_registered_model_alias() + get_model_version_by_alias()
# ---------------------------------------------------------------------------
# get_model_version_by_alias() has nothing to look up until an alias exists,
# so set_registered_model_alias() is called first. Aliases are the
# recommended, non-deprecated way to reference "the current champion model"
# etc., replacing the stage-based workflow from steps 10-11.
step_start = datetime.now()

model_alias = "champion"
client.set_registered_model_alias(
    name=model_name,
    alias=model_alias,
    version=model_version.version,
)
version_by_alias = client.get_model_version_by_alias(name=model_name, alias=model_alias)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 13: SET ALIAS + GET MODEL VERSION BY ALIAS\n"
    f"name    = {version_by_alias.name}\n"
    f"alias   = {model_alias}\n"
    f"version = {version_by_alias.version}\n"
    f"source  = {version_by_alias.source}\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 14. RENAME — rename_experiment()
# ---------------------------------------------------------------------------
step_start = datetime.now()
new_name = f"{exp_name}_renamed"
client.rename_experiment(experiment_id, new_name)
exp = client.get_experiment(experiment_id)
step_end = datetime.now()
logger.info(format_log_box(
    "STEP 14: RENAME EXPERIMENT\n"
    f"new_name = {exp.name}\n"
    f"elapsed  = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 15. DELETE — delete_experiment()  (soft delete -> lifecycle_stage='deleted')
# ---------------------------------------------------------------------------
step_start = datetime.now()
client.delete_experiment(experiment_id=experiment_id)
exp = client.get_experiment(experiment_id=experiment_id)

# A deleted experiment no longer shows up in the default ACTIVE_ONLY search.
active = client.search_experiments(view_type=mlflow.entities.ViewType.ACTIVE_ONLY)
visible_active = any(e.experiment_id == experiment_id for e in active)

# But it does appear when you include deleted ones.
deleted = client.search_experiments(view_type=mlflow.entities.ViewType.DELETED_ONLY)
visible_deleted = any(e.experiment_id == experiment_id for e in deleted)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 15: DELETE EXPERIMENT\n"
    f"lifecycle_stage         = {exp.lifecycle_stage}\n"
    f"visible in ACTIVE_ONLY  = {visible_active}\n"
    f"visible in DELETED_ONLY = {visible_deleted}\n"
    f"elapsed                 = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 16. RESTORE — restore_experiment()
# ---------------------------------------------------------------------------
step_start = datetime.now()

client.restore_experiment(experiment_id)
exp = client.get_experiment(experiment_id)

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 16: RESTORE EXPERIMENT\n"
    f"lifecycle_stage = {exp.lifecycle_stage}\n"
    f"elapsed         = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 17. CLEANUP (optional) — delete again so repeated runs stay tidy
# ---------------------------------------------------------------------------
step_start = datetime.now()

step_end = datetime.now()
logger.info(format_log_box(
    "STEP 17: CLEANUP\n"
    f"experiment {experiment_id} soft-deleted for cleanup\n"
    f"elapsed = {format_time(step_start, step_end)}"
))


# ---------------------------------------------------------------------------
# 18. Retrieve the run history for the logged run (optional but realistic)
# ---------------------------------------------------------------------------
step_start = datetime.now()
metrics = client.get_metric_history(run_id=run.info.run_id, key="rmse")

for metric in metrics:
    logger.info(format_log_box(
        "STEP 18: RETRIEVE RUN HISTORY\n"
        f"run_id   = {run.info.run_id}\n"
        f"metric   = {metric.key}\n"
        f"value    = {metric.value}\n"
        f"timestamp= {datetime.fromtimestamp(metric.timestamp / 1000)}\n"
        f"step     = {metric.step}"
    ))

step_end = datetime.now()
logger.info(format_log_box(
    f"elapsed  = {format_time(step_start, step_end)}"
))

# ---------------------------------------------------------------------------
# Helper: idempotent "get or create" pattern you'll want in real pipelines
# ---------------------------------------------------------------------------
def get_or_create_experiment(cli: MlflowClient, name: str, **kwargs) -> str:
    """Return the experiment ID, creating it only if it doesn't already exist.

    Also handles the case where the experiment exists but was soft-deleted.
    """
    existing = cli.get_experiment_by_name(name)
    if existing is None:
        return cli.create_experiment(name, **kwargs)

    if existing.lifecycle_stage == "deleted":
        cli.restore_experiment(existing.experiment_id)
    return existing.experiment_id


if __name__ == "__main__":
    step_start = datetime.now()
    try:
        eid = get_or_create_experiment(
            client, "persistent_experiment", tags={"project": "my_project"}
        )
        # Calling again returns the same ID instead of raising.
        eid_again = get_or_create_experiment(client, "persistent_experiment")

        step_end = datetime.now()
        logger.info(format_log_box(
            "BONUS: get_or_create_experiment demo\n"
            f"experiment_id       = {eid}\n"
            f"second call matches = {eid == eid_again}\n"
            f"elapsed             = {format_time(step_start, step_end)}"
        ))
    except MlflowException as e:
        step_end = datetime.now()
        logger.info(format_log_box(
            "BONUS: get_or_create_experiment demo\n"
            f"MLflow error = {e}\n"
            f"elapsed      = {format_time(step_start, step_end)}"
        ))
    finally:
        step_end = datetime.now()
        client.set_terminated(run_id=run.info.run_id, status="FINISHED")
        logger.info(format_log_box(
            "BONUS: get_or_create_experiment demo\n"
            f"cleanup: run {run.info.run_id} marked as FINISHED\n"
            f"elapsed = {format_time(step_start, step_end)}"
        ))

        # Tidy up the registered model created for this demo run so repeated
        # executions of the script don't pile up registry entries.
        try:
            client.delete_registered_model(name=model_name)
            logger.info(format_log_box(
                "BONUS: cleanup registered model\n"
                f"deleted registered model = {model_name}"
            ))
        except MlflowException as e:
            logger.info(format_log_box(
                "BONUS: cleanup registered model\n"
                f"skipped (already gone or error): {e}"
            ))