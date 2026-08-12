# ============================================================
# 1. IMPORTS
# ============================================================
import mlflow

# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================
models = ["elasticnet"]
entry_point = "Training"

# ============================================================
# 3. TRACKING SERVER SETUP
# ============================================================
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# ============================================================
# 4. RUN THE MLFLOW PROJECT FOR EACH MODEL
# ============================================================
for experiment_name in models:
    mlflow.projects.run(uri=".", entry_point=entry_point, experiment_name=experiment_name, env_manager="conda")