# ============================================================
# 1. IMPORTS
# ============================================================
import mlflow.sagemaker
from mlflow.deployments import get_deploy_client

# ============================================================
# 2. DEPLOYMENT TARGET CONFIG
# ============================================================
endpoint_name = "prod-endpoint"
model_uri = "s3://mlflow-project-artifacts/4/d2ad59e0241c4f6f9212ff7e22ca780a/artifacts/XGBRegressor"

# ============================================================
# 3. SAGEMAKER DEPLOYMENT CONFIGURATION
# ============================================================
# Parameters controlling how the model is packaged, hosted,
# and scaled on SageMaker
config = {
    "execution_role_arn": "arn:aws:iam::816680701120:role/house-price-role",
    "bucket_name": "mlflow-project-artifacts",
    "image_url": "816680701120.dkr.ecr.us-east-1.amazonaws.com/xgb:2.9.1",
    "region_name": "us-east-1",
    "archive": False,
    "instance_type": "ml.m5.xlarge",
    "instance_count": 1,
    "synchronous": True
}

# ============================================================
# 4. INITIALIZE DEPLOYMENT CLIENT
# ============================================================
# Targets SageMaker as the deployment backend
client = get_deploy_client("sagemaker")

# ============================================================
# 5. CREATE THE DEPLOYMENT
# ============================================================
# Deploys the registered model artifact to a SageMaker endpoint
client.create_deployment(name=endpoint_name, model_uri=model_uri, flavor="python_function", config=config)