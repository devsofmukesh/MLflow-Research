# ============================================================
# 1. IMPORTS
# ============================================================
import numpy as np
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error

# ============================================================
# 2. EVALUATION METRICS FUNCTION
# ============================================================
def eval_metrics(y_true, y_pred):
    # --------------------------------------------------
    # 2a. Compute individual metrics (RMSE, MAPE, R2)
    # --------------------------------------------------
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    # --------------------------------------------------
    # 2b. Package results into a dictionary
    # --------------------------------------------------
    metrics = {"RMSE": rmse, "MAPE": mape, "R2": r2}

    return metrics

# ============================================================
# 3. BOX-FORMATTING UTILITIES FOR CONSOLE OUTPUT
# ============================================================
def format_box(message: str) -> str:
    """Format a multi-line message inside an ASCII box for better console display."""
    lines     = str(message).splitlines() or [""]
    max_width = max(len(line) for line in lines)
    border    = "+" + "-" * (max_width + 2) + "+"
    boxed_lines = [f"| {line.ljust(max_width)} |" for line in lines]
    return "\n".join([border, *boxed_lines, border])