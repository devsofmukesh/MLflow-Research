# ============================================================
# Imports
# ============================================================

# Standard library imports
import os
import logging
import sklearn
import datetime
import warnings
import argparse
import platform

# Third-party imports
import mlflow
import numpy as np
import pandas as pd
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from mlflow.data.pandas_dataset import from_pandas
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
parser.add_argument("--alpha", nargs="+", type=float, required=False, default=[0.01, 0.1, 0.5, 1.0])  # Regularisation strength
parser.add_argument("--l1_ratio", nargs="+", type=float, required=False, default=[0.2, 0.5, 0.8, 0.9])  # L1 vs L2 mix ratio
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
    return f"{time_taken} (HH:MM:SS)"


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

    train, test = train_test_split(data, random_state=42)       # Default 75/25 split

    # Separate features (X) from the target label (y)
    train_x = train.drop(["quality"], axis=1)  # Training features
    test_x  = test.drop(["quality"], axis=1)   # Test features
    train_y = train[["quality"]]               # Training labels (score 3–9)
    test_y  = test[["quality"]]                # Test labels

    # ------------------------------------------------------------
    # Hyperparameter Configuration
    # ------------------------------------------------------------

    # Set up multiple experiments for different regression models (Ridge, Lasso, ElasticNet) to compare performance
    experiments = [
        ("experiment_ridge", Ridge),
        ("experiment_lasso", Lasso),
        ("experiment_elasticnet", ElasticNet),
    ]

    # Iterate over each experiment and model class to train, evaluate, and log results in MLflow
    for experiment_name, model in experiments:

        # Create or set the MLflow experiment for this model type to organize runs and results
        experiment = mlflow.set_experiment(experiment_name=experiment_name)

        # Define tags for the MLflow run to provide metadata about the model, dataset, framework, author, and development stage
        tags = {
            "model": model.__name__, "dataset": "Wine Quality", "framework": "scikit-learn",
            "author": "Mukesh Kumar", "stage": "development"
        }

        # Print the experiment name and ID in a formatted box for clarity
        print(format_box(f"Experiment Name: {experiment.name}, Experiment ID: {experiment.experiment_id}"))

        # ------------------------------------------------------------
        # Run Tracking
        # ------------------------------------------------------------

        # Enable system metrics logging for this run to capture resource usage and performance metrics automatically
        mlflow.enable_system_metrics_logging()

        # Iterate over all combinations of alpha and l1_ratio hyperparameters to train and evaluate models
        for alpha, l1_ratio in zip(args.alpha, args.l1_ratio):

            # Start an MLflow run within the context of the specified experiment to log parameters and metrics for this model training session
            with mlflow.start_run(experiment_id=experiment.experiment_id, tags=tags) as run:

                # Record the start time of the run
                start_time = datetime.datetime.now()

                # Print the current/previous run name and ID in a formatted box for clarity
                print(format_box(f"Current Run Name: {run.info.run_name}, Current Run ID: {run.info.run_id}"))
                client = mlflow.MlflowClient()
                runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=2)
                if len(runs) > 1:
                    previous_run = runs[1]
                    print(format_box(f"Previous Run Name: {previous_run.info.run_name}, Previous Run ID: {previous_run.info.run_id}"))
                else:
                    print(format_box("No previous run found."))

                # Create an MLflow dataset object from the training DataFrame for tracking and reproducibility
                dataset = from_pandas(df=train, source="red-wine-quality.csv", name="wine-quality-train")

                # ------------------------------------------------------------
                # Model Training
                # ------------------------------------------------------------

                # Instantiate the defined model with specified hyperparameters and fit it to the training data
                if model is ElasticNet:
                    linear_model = model(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
                else:
                    linear_model = model(alpha=alpha, random_state=42)
                linear_model.fit(X=train_x, y=train_y)

                # Save the model coefficients to a CSV file for future reference
                coefficients = (
                    pd.DataFrame(data={"feature": train_x.columns, "coefficient": linear_model.coef_})
                    .sort_values(by="coefficient", key=lambda s: s.abs(), ascending=False)
                )                                   

                # ------------------------------------------------------------
                # Evaluation
                # ------------------------------------------------------------

                # Generate predictions on the test set and compute evaluation metrics
                predicted_qualities = linear_model.predict(X=test_x)                                     
                signature = infer_signature(model_input=train_x, model_output=predicted_qualities)
                (rmse, mae, r2)     = eval_metrics(actual=test_y, pred=predicted_qualities)
                predictions = pd.DataFrame(data={"actual": test_y["quality"].values.flatten(), "predicted": predicted_qualities})

                # ------------------------------------------------------------
                # Results Output
                # ------------------------------------------------------------

                # Build a formatted multi-line result block and print inside a box
                result_message = (
                    f"{model.__name__} Model Results\n"
                    f"{'─' * 30}\n"
                    f"  alpha    : {alpha}\n"
                )
                if model is ElasticNet:
                    result_message += f"  l1_ratio : {l1_ratio}\n"
                result_message += (
                    f"{'─' * 30}\n"
                    f"  RMSE     : {rmse:.4f}   (lower is better)\n"
                    f"  MAE      : {mae:.4f}   (lower is better)\n"
                    f"  R2       : {r2:.4f}   (closer to 1.0 is better)"
                )
                print(format_box(result_message))

                # ------------------------------------------------------------
                # MLflow Logging
                # ------------------------------------------------------------

                # Log the hyperparameters and evaluation metrics to MLflow for this run, and save the trained model artifact for future reference
                params = {
                    "alpha": alpha,
                    "random_state": 42,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "n_features": train_x.shape[1],
                    "python_version": platform.python_version(),
                    "sklearn_version": sklearn.__version__,
                    "numpy_version": np.__version__,
                    "pandas_version": pd.__version__,
                }
                if model is ElasticNet:
                    params["l1_ratio"] = l1_ratio
                params["model"] = model.__name__
                mlflow.log_params(params=params)
                mlflow.log_metrics({
                    "rmse": rmse,
                    "mae": mae,
                    "r2": r2
                })

                # Create directories for storing coefficients and predictions if they don't exist
                os.makedirs(os.path.join(os.getcwd(), "coefficients"), exist_ok=True)
                os.makedirs(os.path.join(os.getcwd(), "predictions"), exist_ok=True)

                # Create unique artifact filenames for this run
                coefficients_file = os.path.join(os.getcwd(), "coefficients", f"coefficients_{model.__name__.lower()}_{alpha}.csv")
                predictions_file = os.path.join(os.getcwd(), "predictions", f"predictions_{model.__name__.lower()}_{alpha}.csv")

                if model is ElasticNet:
                    coefficients_file = os.path.join(os.getcwd(), "coefficients", f"coefficients_{model.__name__.lower()}_{alpha}_{l1_ratio}.csv")
                    predictions_file = os.path.join(os.getcwd(), "predictions", f"predictions_{model.__name__.lower()}_{alpha}_{l1_ratio}.csv")
                coefficients.to_csv(coefficients_file, index=False)
                predictions.to_csv(predictions_file, index=False)

                # Log dataset, source code, artifacts, and trained model
                mlflow.log_input(dataset=dataset, context="training")
                mlflow.log_artifact(local_path=__file__, artifact_path="source")
                mlflow.log_artifact(local_path=coefficients_file, artifact_path="model")
                mlflow.log_artifact(local_path=predictions_file, artifact_path="predictions")
                mlflow.log_artifact(local_path="data/red-wine-quality.csv", artifact_path="dataset")

                mlflow.sklearn.log_model(
                    sk_model=linear_model,
                    name=model.__name__.lower(),
                    serialization_format="skops",
                    input_example=train_x.head(5),
                    signature=signature,
                )
                # ------------------------------------------------------------
                # Execution Time
                # ------------------------------------------------------------

                # Record the end time of the script execution
                end_time = datetime.datetime.now()

                # Print the total execution time
                print(format_box(format_time(start_time, end_time)))

                # Log the execution time as an MLflow metric
                mlflow.set_tag(key="execution_time", value=format_time(start_time, end_time))