# ============================================================
# Imports
# ============================================================

# Standard library imports
import os
import json
import joblib
import sklearn
import logging
import datetime
import warnings
import argparse
import textwrap
import colorlog
import cloudpickle

# Third-party imports
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import mlflow.sklearn
from matplotlib import pyplot as plt
from mlflow.models import make_metric
from mlflow.models import infer_signature
from mlflow.models import MetricThreshold
from mlflow.data.pandas_dataset import from_pandas

from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from mlflow.models.evaluation.validation import ModelValidationFailedException

# ============================================================
# Logging Configuration
# ============================================================

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

import colorlog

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
logger.propagate = False  # prevents double-printing if root logger also has a handler

# Force MLflow's own loggers to use the colored handler too
mlflow_logger = logging.getLogger("mlflow")
mlflow_logger.handlers.clear()      # remove MLflow's own default handler(s)
mlflow_logger.addHandler(handler)
mlflow_logger.setLevel(logging.INFO)
mlflow_logger.propagate = False

# shap also configures its own logger separately
shap_logger = logging.getLogger("shap")
shap_logger.handlers.clear()
shap_logger.addHandler(handler)
shap_logger.setLevel(logging.INFO)
shap_logger.propagate = False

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
parser.add_argument("--alpha", type=str, required=False, default="[0.01,0.1,0.5]")
parser.add_argument("--l1_ratio", type=str, required=False, default="[0.2,0.5,0.8]")
parser.add_argument("--model", type=str, required=False, default=None, choices=["ridge", "lasso", "elasticnet"])

args = parser.parse_args()
alphas = json.loads(args.alpha)
l1_ratios = json.loads(args.l1_ratio)

# End the parent run created by `mlflow run`
if mlflow.active_run():
    print("Ending MLflow Project parent run:", mlflow.active_run().info.run_id)
    mlflow.end_run()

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
    train_y = train[["quality"]]               # Training labels (score 3-9)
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
    ALL_EXPERIMENTS = {
        "ridge": ("experiment_ridge", Ridge),
        "lasso": ("experiment_lasso", Lasso),
        "elasticnet": ("experiment_elasticnet", ElasticNet),
    }

    # No --model given (e.g. `python main.py` or `mlflow run .`): run all three, as before.
    # --model given (e.g. by run.py, one subprocess per model): run only that one.
    experiments = [ALL_EXPERIMENTS[args.model]] if args.model else list(ALL_EXPERIMENTS.values())

    # Iterate over each experiment and model class to train, evaluate, and log results in MLflow
    for experiment_name, model in experiments:

        # Create or set the MLflow experiment for this model type to organize runs and results
        experiment = mlflow.set_experiment(experiment_name=experiment_name)

        # Define tags for the MLflow run to provide metadata about the model, dataset, framework, author, and development stage
        tags = {
            "model": model.__name__, "dataset": "Wine Quality", "framework": "scikit-learn",
            "author": "Mukesh Kumar", "stage": "development", "email": "devsofmukesh@gmail.com"
        }

        # Print the experiment name and ID in a formatted box for clarity
        logger.info(format_log_box(f"Experiment Name: {experiment.name}, Experiment ID: {experiment.experiment_id}"))

        # ------------------------------------------------------------
        # Run Tracking
        # ------------------------------------------------------------

        # Enable system metrics logging for this run to capture resource usage and performance metrics automatically
        mlflow.enable_system_metrics_logging()

        # Iterate over all combinations of alpha and l1_ratio hyperparameters to train and evaluate models
        for alpha, l1_ratio in zip(alphas, l1_ratios):

            # Start an MLflow run within the context of the specified experiment to log parameters and metrics for this model training session
            with mlflow.start_run(experiment_id=experiment.experiment_id, tags=tags) as run:

                # Record the start time of the run
                start_time = datetime.datetime.now()

                # Print the current/previous run name and ID in a formatted box for clarity
                logger.info(format_log_box(f"Current Run Name: {run.info.run_name}, Current Run ID: {run.info.run_id}"))
                client = mlflow.MlflowClient()
                runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=2)
                if len(runs) > 1:
                    previous_run = runs[1]
                    logger.info(format_log_box(f"Previous Run Name: {previous_run.info.run_name}, Previous Run ID: {previous_run.info.run_id}"))
                else:
                    logger.info(format_log_box("No previous run found."))

                # Create an MLflow dataset object from the training DataFrame for tracking and reproducibility
                dataset = from_pandas(df=train, source="red-wine-quality.csv", name="wine-quality-train")

                # ------------------------------------------------------------
                # Model Training
                # ------------------------------------------------------------

                # Baseline model that predicts the mean of the training labels
                baseline_model = DummyRegressor(strategy="mean")
                baseline_model.fit(X=train_x, y=train_y)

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

                # Generate baseline predictions on the test set for comparison with the trained model
                baseline_predictions = baseline_model.predict(X=test_x)
                baseline_signature = infer_signature(model_input=train_x, model_output=baseline_predictions)
                (bl_rmse, bl_mae, bl_r2) = eval_metrics(actual=test_y, pred=baseline_predictions)

                # Generate predictions on the test set and compute evaluation metrics
                predicted_qualities = linear_model.predict(X=test_x)                                     
                signature = infer_signature(model_input=train_x, model_output=predicted_qualities)
                (rmse, mae, r2)     = eval_metrics(actual=test_y, pred=predicted_qualities)
                predictions = pd.DataFrame(data={"actual": test_y["quality"].values.flatten(), "predicted": predicted_qualities})

                # ------------------------------------------------------------
                # Results Output
                # ------------------------------------------------------------

                # Build a formatted multi-line baseline result block and print inside a box
                baseline_result_message = (
                    f"Baseline Model Results\n"
                    f"{'-' * 30}\n"
                    f"  RMSE     : {bl_rmse:.4f}   (lower is better)\n"
                    f"  MAE      : {bl_mae:.4f}   (lower is better)\n"
                    f"  R2       : {bl_r2:.4f}   (closer to 1.0 is better)"
                )
                logger.info(format_log_box(baseline_result_message))

                # Build a formatted multi-line result block and print inside a box
                result_message = (
                    f"{model.__name__} Tuned Model Results\n"
                    f"{'-' * 30}\n"
                    f"  alpha    : {alpha}\n"
                )
                if model is ElasticNet:
                    result_message += f"  l1_ratio : {l1_ratio}\n"
                result_message += (
                    f"{'-' * 30}\n"
                    f"  RMSE     : {rmse:.4f}   (lower is better)\n"
                    f"  MAE      : {mae:.4f}   (lower is better)\n"
                    f"  R2       : {r2:.4f}   (closer to 1.0 is better)"
                )
                logger.info(format_log_box(result_message))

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

                # Save 
                baseline_model_path = os.path.join(os.getcwd(), f"baseline_model_{model.__name__.lower()}.pkl")
                joblib.dump(value=baseline_model, filename=baseline_model_path)
                baseline_artifacts = {"baseline_model" : baseline_model_path}


                # Save the trained scikit-learn model to a local file using joblib for future use and reproducibility
                sklearn_model_path = os.path.join(os.getcwd(), f"sklearn_model_{model.__name__.lower()}_{alpha}.pkl")
                if model is ElasticNet:
                    sklearn_model_path = os.path.join(os.getcwd(), f"sklearn_model_{model.__name__.lower()}_{alpha}_{l1_ratio}.pkl")
                joblib.dump(value=linear_model, filename=sklearn_model_path)
                artifacts = {"sklearn_model" : sklearn_model_path}

                # Define a custom MLflow Python function wrapper for the trained scikit-learn model to enable deployment and inference
                class SklearnWrapper(mlflow.pyfunc.PythonModel):

                    def __init__(self, artifact_name):
                        self.artifact_name = artifact_name

                    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
                        """Load the trained scikit-learn model from the specified artifact path when the MLflow Model is loaded for inference."""
                        self.sklearn_model = joblib.load(context.artifacts[self.artifact_name])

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

                    # Log the baseline model as an MLflow Model with a custom Python function wrapper for deployment and inference
                    baseline_model_info = mlflow.pyfunc.log_model(
                        artifact_path="baseline_sklearn_mlflow_pyfunc",
                        python_model=SklearnWrapper(artifact_name="baseline_model"),
                        artifacts=baseline_artifacts,
                        code_paths=[__file__],
                        conda_env=conda_env,
                        signature=baseline_signature,
                        input_example=train_x.head(5),
                        # registered_model_name=f"baseline_{model.__name__.lower()}_model-api"
                    )

                    # Log the trained scikit-learn model as an MLflow Model with a custom Python function wrapper for deployment and inference
                    model_info = mlflow.pyfunc.log_model(
                        artifact_path="sklearn_mlflow_pyfunc",
                        python_model=SklearnWrapper(artifact_name="sklearn_model"),
                        artifacts=artifacts,
                        code_paths=[__file__],
                        conda_env=conda_env,
                        signature=signature,
                        input_example=train_x.head(5),
                        # registered_model_name=f"sklearn_{model.__name__.lower()}_model-api"
                    )

                    # Register the trained baseline scikit-learn model in the MLflow Model Registry for versioning and deployment (second method)
                    mlflow.register_model(model_uri=baseline_model_info.model_uri, name=f"baseline_{model.__name__.lower()}_model-api")

                    # Register the trained scikit-learn model in the MLflow Model Registry for versioning and deployment (second method)
                    mlflow.register_model(model_uri=model_info.model_uri, name=f"sklearn_{model.__name__.lower()}_model-api")

                    def squaredDifferencePlusOne(dataframe, _builtin_metrics):
                        """Custom metric function to compute the sum of squared differences plus one."""
                        return np.sum(np.abs(dataframe["target"] - dataframe["prediction"] + 1) ** 2)

                    def sumOnTargetsDividedByTwo(dataframe, builtin_metrics):
                        """Custom metric function to compute the sum of target values divided by two."""
                        return builtin_metrics["sum_on_target"] / 2
                    
                    # Define custom metrics for the MLflow Model evaluation, including squared difference plus one and sum on targets divided by two
                    squared_difference_plus_one_metric = make_metric(eval_fn=squaredDifferencePlusOne, greater_is_better=False, name="squared_difference_plus_one")
                    sum_on_targets_divided_by_two_metric = make_metric(eval_fn=sumOnTargetsDividedByTwo, greater_is_better=True, name="sum_on_targets_divided_by_two")

                    def predictionTargetScatter(dataframe, _builtin_metrics, artifact_path):
                        plt.figure(figsize=(15, 6))
                        sns.scatterplot(x=dataframe["prediction"], y=dataframe["target"], alpha=0.6)
                        plt.xlabel(xlabel="Predicted Values")
                        plt.ylabel(ylabel="Actual Values")
                        plt.title(label="Predicted vs Actual Values")
                        plt.grid(visible=True, linestyle="--", alpha=0.7)
                        save_path = os.path.join(artifact_path, "predicted_vs_actual_scatter.png")
                        plt.savefig(fname=save_path)
                        return {"example_scatter_plot_artifact": save_path}
                    
                    # Use the URI returned directly from log_model instead of mlflow.get_artifact_uri
                    artifact_uri = model_info.model_uri

                    # Use the URI returned directly from log_model for the baseline model instead of mlflow.get_artifact_uri
                    baseline_artifact_uri = baseline_model_info.model_uri

                    # Define thresholds for the evaluation metrics to determine if the model meets performance criteria
                    thresholds = {
                        "mean_squared_error": MetricThreshold(
                            threshold=0.6, # Maximum acceptable MSE for the model to be considered valid
                            min_absolute_change=0.01, # Minimum absolute change compared to baseline
                            min_relative_change=0.05, # Minimum relative change compared to baseline
                            greater_is_better=False # Lower MSE is better, so set to False
                        )
                    }

                    # Evaluate the baseline model separately
                    baseline_eval_result = mlflow.evaluate(
                        model=baseline_artifact_uri,
                        data=test,
                        targets="quality",
                        model_type="regressor",
                        evaluators=["default"],
                    )

                    # Evaluate the fine-tuned (candidate) model
                    candidate_eval_result = mlflow.evaluate(
                        model=artifact_uri,
                        data=test,
                        targets="quality",
                        model_type="regressor",
                        evaluators=["default"],
                        dataset_path="wine-quality-test-set",
                        extra_metrics=[squared_difference_plus_one_metric, sum_on_targets_divided_by_two_metric],
                        custom_artifacts=[predictionTargetScatter],
                    )

                    try:
                        mlflow.validate_evaluation_results(
                            validation_thresholds=thresholds,
                            candidate_result=candidate_eval_result,
                            baseline_result=baseline_eval_result,
                        )
                        mlflow.set_tag(key="meets_validation_threshold", value="True")
                        lines = [f"{model.__name__} PASSED validation threshold", "-" * 30]
                        for metric_name, threshold in thresholds.items():
                            candidate_value = candidate_eval_result.metrics.get(metric_name)
                            direction = "Lower is better" if not threshold.greater_is_better else "Higher is better"
                            lines.append(f"  Threshold : {threshold.threshold}")
                            lines.append(f"  Estimated : {candidate_value:.4f}")
                            lines.append(f"  {direction}")
                        logger.info(format_log_box("\n".join(lines)))

                    except ModelValidationFailedException as e:
                        mlflow.set_tag(key="meets_validation_threshold", value="False")
                        lines = [f"{model.__name__} FAILED validation threshold", "-" * 30]
                        for metric_name, threshold in thresholds.items():
                            candidate_value = candidate_eval_result.metrics.get(metric_name)
                            baseline_value = baseline_eval_result.metrics.get(metric_name)
                            lines.append(f"  metric    : {metric_name}")
                            lines.append(f"  candidate : {candidate_value:.4f}")
                            lines.append(f"  baseline  : {baseline_value:.4f}")
                            lines.append(f"  threshold : {threshold.threshold}")
                        lines.append("-" * 30)
                        lines.append("Reason:")
                        lines.extend(textwrap.wrap(str(e), width=120))
                        logger.warning(format_log_box("\n".join(lines)))
                finally:
                    # Clean up the temporary sklearn model file after logging it to MLflow to avoid cluttering the local directory
                    if os.path.exists(sklearn_model_path):
                        os.remove(sklearn_model_path)

                # Define the path where the trained model will be saved locally, including the model name and hyperparameters for clarity
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(os.getcwd(), "models", f"{model.__name__}_{alpha}", timestamp)
                if model is ElasticNet:
                    save_path = os.path.join(os.getcwd(), "models", f"{model.__name__}_{alpha}_{l1_ratio}", timestamp)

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