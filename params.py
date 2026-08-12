# ============================================================
# 1. HYPERPARAMETER GRIDS FOR MODEL TUNING
# ============================================================

# ------------------------------------------------------------
# 2. Ridge Regression
# ------------------------------------------------------------
ridge_param_grid = {
    'alpha': [0.1, 1.0, 10.0],             # Regularization strength
    'fit_intercept': [True, False],        # Whether to calculate the intercept
}

# ------------------------------------------------------------
# 3. ElasticNet Regression
# ------------------------------------------------------------
elasticnet_param_grid = {
    'alpha': [0.1, 1.0, 10.0],             # Regularization strength
    'l1_ratio': [0.2, 0.5, 0.8],           # Mix between L1 (Lasso) and L2 (Ridge) penalty
    'fit_intercept': [True, False],        # Whether to calculate the intercept
}

# ------------------------------------------------------------
# 4. XGBoost Regressor
# ------------------------------------------------------------
xgb_param_grid = {
    'n_estimators': [100, 200, 300],       # Number of boosting rounds
    'learning_rate': [0.01, 0.1, 0.2],     # Step size shrinkage to prevent overfitting
    'max_depth': [3, 4, 5],                # Maximum depth of each tree
    'min_child_weight': [1, 2, 3],         # Minimum sum of instance weight needed in a child
    'subsample': [0.8, 0.9, 1.0],          # Fraction of samples used for training
    'colsample_bytree': [0.8, 0.9, 1.0],   # Fraction of features used per tree
    'gamma': [0, 0.1, 0.2],                # Min loss reduction to make a further split
    'reg_alpha': [0, 0.1, 1.0],            # L1 regularization on weights
    'reg_lambda': [0, 0.1, 1.0],           # L2 regularization on weights
}