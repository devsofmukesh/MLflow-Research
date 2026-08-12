# ============================================================
# 1. IMPORTS
# ============================================================
import mlflow
import numpy as np
from utils import eval_metrics
from xgboost import XGBRegressor
from data import X_train, X_val, y_train, y_val
from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import Ridge, ElasticNet
from params import ridge_param_grid, elasticnet_param_grid, xgb_param_grid

# ============================================================
# 2. HYPERPARAMETER SWEEP — ELASTICNET
# ============================================================
# Loop through the hyperparameter combinations and log results in separate runs
for params in ParameterGrid(elasticnet_param_grid):
    with mlflow.start_run():

        # --------------------------------------------------
        # 2a. Train model
        # --------------------------------------------------
        lr = ElasticNet(**params)
        lr.fit(X_train, y_train)

        # --------------------------------------------------
        # 2b. Predict and evaluate
        # --------------------------------------------------
        y_pred = lr.predict(X_val)
        metrics = eval_metrics(y_val, y_pred)

        # --------------------------------------------------
        # 2c. Log datasets used
        # --------------------------------------------------
        mlflow.log_input(mlflow.data.from_numpy(X_train.toarray()), context='Training dataset')
        mlflow.log_input(mlflow.data.from_numpy(X_val.toarray()), context='Validation dataset')

        # --------------------------------------------------
        # 2d. Log hyperparameters
        # --------------------------------------------------
        mlflow.log_params(params)

        # --------------------------------------------------
        # 2e. Log metrics
        # --------------------------------------------------
        mlflow.log_metrics(metrics)

        # --------------------------------------------------
        # 2f. Log the trained model
        # --------------------------------------------------
        mlflow.sklearn.log_model(
            lr, "ElasticNet", input_example=mlflow.data.from_numpy(X_train.toarray()), 
            code_paths=['train.py', 'data.py', 'params.py', 'utils.py']
        )