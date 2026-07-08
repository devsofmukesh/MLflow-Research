# ============================================================
# Imports
# ============================================================

# Standard library imports
import os
import joblib
import sklearn
import logging
import datetime
import warnings
import argparse
import cloudpickle

# Third-party imports
import mlflow
import numpy as np
import pandas as pd
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.data.pandas_dataset import from_pandas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ============================================================
# Logging Configuration
# ============================================================

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)

mlflow.sklearn.autolog(
    log_input_examples=False,
    log_model_signatures=False,
    log_models=False,
    silent=False
)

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

    # ------------------------------------------------------------
    # Train / Test Split
    # ------------------------------------------------------------

    train, test = train_test_split(data, random_state=42)       # Default 75/25 split

    # Separate features (X) from the target label (y)
    train_x = train.drop(["quality"], axis=1)  # Training features
    test_x  = test.drop(["quality"], axis=1)   # Test features
    train_y = train[["quality"]]               # Training labels (score 3–9)
    test_y  = test[["quality"]]                # Test labels

    # Save the dataset and train/test splits to a local "data" directory for reproducibility and future reference
    os.makedirs(os.path.join(os.getcwd(), "data"), exist_ok=True)
    data.to_csv(path_or_buf=os.path.join(os.getcwd(), "data", "red-wine-quality.csv"), index=False)
    train.to_csv(path_or_buf=os.path.join(os.getcwd(), "data", "red-wine-quality-train.csv"), index=False)
    test.to_csv(path_or_buf=os.path.join(os.getcwd(), "data", "red-wine-quality-test.csv"), index=False)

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
                # MLflow Logging (Artifacts and Tags only, model is logged automatically by mlflow.sklearn.autolog)
                # ------------------------------------------------------------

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

                # Log sample dataset, source code, artifacts, and trained model
                mlflow.log_artifact(local_path=__file__, artifact_path="source")
                mlflow.log_artifact(local_path=coefficients_file, artifact_path="coefficients")
                mlflow.log_artifact(local_path=predictions_file, artifact_path="predictions")
                mlflow.log_artifact(local_path=os.path.join(os.getcwd(), "data", "red-wine-quality.csv"), artifact_path="dataset")
                mlflow.log_artifact(local_path=os.path.join(os.getcwd(), "data", "red-wine-quality-train.csv"), artifact_path="dataset")
                mlflow.log_artifact(local_path=os.path.join(os.getcwd(), "data", "red-wine-quality-test.csv"), artifact_path="dataset")

                # Save the trained scikit-learn model to a local file using joblib for future use and reproducibility
                sklearn_model_path = os.path.join(os.getcwd(), f"sklearn_model_{model.__name__.lower()}_{alpha}.pkl")
                if model is ElasticNet:
                    sklearn_model_path = os.path.join(os.getcwd(), f"sklearn_model_{model.__name__.lower()}_{alpha}_{l1_ratio}.pkl")
                joblib.dump(value=linear_model, filename=sklearn_model_path)
                artifacts = {"sklearn_model" : sklearn_model_path}

                # Define a custom MLflow Python function wrapper for the trained scikit-learn model to enable deployment and inference
                class SklearnWrapper(mlflow.pyfunc.PythonModel):
                    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
                        """Load the trained scikit-learn model from the specified artifact path when the MLflow Model is loaded for inference."""
                        self.sklearn_model = joblib.load(context.artifacts["sklearn_model"])

                    def predict(self, context: mlflow.pyfunc.PythonModelContext, model_input: pd.DataFrame) -> np.ndarray:
                        """Use the loaded scikit-learn model to make predictions on the input data when the MLflow Model is called for inference."""
                        return self.sklearn_model.predict(model_input)

                # Create a Conda environment for the new MLflow Model that contains all necessary dependencies.
                conda_env = {
                    "channels": ["defaults"],
                    "dependencies": [
                        "python={}".format(3.10),
                        "pip",
                        {
                            "pip": [
                                "mlflow=={}".format(mlflow.__version__),
                                "scikit-learn=={}".format(sklearn.__version__),
                                "cloudpickle=={}".format(cloudpickle.__version__),
                            ],
                        },
                    ],
                    "name": "sklearn_env",
                }

                # Log the trained scikit-learn model as an MLflow Model with a custom Python function wrapper for deployment and inference
                try:
                    mlflow.pyfunc.log_model(
                        artifact_path="sklearn_mlflow_pyfunc",
                        python_model=SklearnWrapper(),
                        artifacts=artifacts,
                        code_paths=[__file__],
                        conda_env=conda_env,
                        signature=signature,
                        input_example=train_x.head(5)
                    )

                    # Load the logged MLflow Model and make predictions on the test set to verify that it works correctly
                    loaded_model = mlflow.pyfunc.load_model(model_uri=f"runs:/{run.info.run_id}/sklearn_mlflow_pyfunc")
                    loaded_predictions = loaded_model.predict(data=test_x)
                    (rmse_loaded, mae_loaded, r2_loaded) = eval_metrics(actual=test_y, pred=loaded_predictions)
                    print(format_box(f"Loaded Model Evaluation:\n  RMSE: {rmse_loaded:.4f}\n  MAE: {mae_loaded:.4f}\n  R2: {r2_loaded:.4f}"))
                finally:
                    # Clean up the temporary sklearn model file after logging it to MLflow to avoid cluttering the local directory
                    if os.path.exists(sklearn_model_path):
                        os.remove(sklearn_model_path)

                # Define the path where the trained model will be saved locally, including the model name and hyperparameters for clarity
                save_path = os.path.join(os.getcwd(), "models", f"{model.__name__}_{alpha}")
                if model is ElasticNet:
                    save_path = os.path.join(os.getcwd(), "models", f"{model.__name__}_{alpha}_{l1_ratio}")

                # Log/save the trained model with its signature and an input example for reproducibility and deployment
                # mlflow.sklearn.log_model(sk_model=linear_model, artifact_path="model", signature=signature, input_example=train_x.head(5))
                mlflow.sklearn.save_model(sk_model=linear_model, path=save_path, signature=signature, input_example=train_x.head(5))

                # ------------------------------------------------------------
                # Execution Time
                # ------------------------------------------------------------

                # Record the end time of the script execution
                end_time = datetime.datetime.now()

                # Print the total execution time
                print(format_box(format_time(start_time, end_time)))

                # Log the execution time as an MLflow metric
                mlflow.set_tag(key="execution_time", value=format_time(start_time, end_time))