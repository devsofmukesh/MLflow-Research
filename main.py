# ============================================================
# Imports
# ============================================================

# Standard library imports
import logging
import warnings
import argparse

# Third-party imports
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


# ============================================================
# Command-Line Arguments
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--alpha",    type=float, required=False, default=0.5)  # Regularisation strength
parser.add_argument("--l1_ratio", type=float, required=False, default=0.5)  # L1 vs L2 mix ratio
args = parser.parse_args()


# ============================================================
# Helper Functions
# ============================================================

def eval_metrics(actual, pred):
    """Compute regression evaluation metrics: RMSE, MAE, and R2."""
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae  = mean_absolute_error(actual, pred)
    r2   = r2_score(actual, pred)
    return rmse, mae, r2


def format_box(message: str) -> str:
    """Format a multi-line message inside an ASCII box for better console display."""
    lines     = str(message).splitlines() or [""]
    max_width = max(len(line) for line in lines)
    border    = "+" + "-" * (max_width + 2) + "+"
    boxed_lines = [f"| {line.ljust(max_width)} |" for line in lines]
    return "\n".join([border, *boxed_lines, border])


def format_time(start_time, end_time) -> str:
    """Calculate and format elapsed time between start_time and end_time as HH:MM:SS."""
    total_seconds = int((end_time - start_time).total_seconds())
    hh, remainder = divmod(total_seconds, 3600)
    mm, ss        = divmod(remainder, 60)
    time_taken    = f"{hh:02}:{mm:02}:{ss:02}"
    return f"Execution Time: {time_taken} (HH:MM:SS)"


# ============================================================
# Main Pipeline
# ============================================================

if __name__ == "__main__":

    warnings.filterwarnings("ignore")
    np.random.seed(seed=40)  # Fix seed for reproducibility

    # ------------------------------------------------------------
    # Data Loading & Persistence
    # ------------------------------------------------------------

    # Load the raw dataset from a CSV file and save a local copy for future reference
    data = pd.read_csv(
        filepath_or_buffer="https://raw.githubusercontent.com/myuser114/wine-dataset/refs/heads/main/winequality.csv", 
        sep=";"
    )          
    data.to_csv(path_or_buf="data/red-wine-quality.csv", index=False)

    # ------------------------------------------------------------
    # Train / Test Split
    # ------------------------------------------------------------

    train, test = train_test_split(data)       # Default 75/25 split

    # Separate features (X) from the target label (y)
    train_x = train.drop(["quality"], axis=1)  # Training features
    test_x  = test.drop(["quality"], axis=1)   # Test features
    train_y = train[["quality"]]               # Training labels (score 3–9)
    test_y  = test[["quality"]]                # Test labels

    # ------------------------------------------------------------
    # Model Training
    # ------------------------------------------------------------

    alpha    = args.alpha     # Regularisation strength from CLI
    l1_ratio = args.l1_ratio  # L1 vs L2 balance from CLI

    # Instantiate the ElasticNet regression model with specified hyperparameters and fit it to the training data
    lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    lr.fit(X=train_x, y=train_y)                                          

    # ------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------

    # Generate predictions on the test set and compute evaluation metrics
    predicted_qualities = lr.predict(X=test_x)                                     
    (rmse, mae, r2)     = eval_metrics(actual=test_y, pred=predicted_qualities)

    # ------------------------------------------------------------
    # Results Output
    # ------------------------------------------------------------

    # Build a formatted multi-line result block and print inside a box
    result_message = (
        f"ElasticNet Model Results\n"
        f"{'─' * 30}\n"
        f"  alpha    : {alpha}\n"
        f"  l1_ratio : {l1_ratio}\n"
        f"{'─' * 30}\n"
        f"  RMSE     : {rmse:.4f}   (lower is better)\n"
        f"  MAE      : {mae:.4f}   (lower is better)\n"
        f"  R2       : {r2:.4f}   (closer to 1.0 is better)"
    )
    print(format_box(result_message))