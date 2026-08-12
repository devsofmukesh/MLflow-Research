# ============================================================
# 1. IMPORTS
# ============================================================
import json
import boto3
from data import test
from utils import format_box

# ============================================================
# 2. ENDPOINT CONFIGURATION
# ============================================================
endpoint_name = "prod-endpoint"
region = 'us-east-1'

# ============================================================
# 3. INITIALIZE SAGEMAKER CLIENTS
# ============================================================
sm = boto3.client('sagemaker', region_name=region)
smrt = boto3.client('runtime.sagemaker', region_name=region)

# ============================================================
# 4. PREPARE PAYLOAD
# ============================================================
# Take first 20 test rows, convert sparse matrix to dense array,
# drop the last column (assumed to be a non-feature/target column),
# and format as JSON for the endpoint
test_data_json = json.dumps(obj={'instances': test[:20].toarray()[:, :-1].tolist()})

# ============================================================
# 5. INVOKE THE ENDPOINT
# ============================================================
prediction = smrt.invoke_endpoint(EndpointName=endpoint_name, Body=test_data_json, ContentType='application/json')

# ============================================================
# 6. PARSE AND DISPLAY THE RESPONSE
# ============================================================
prediction = prediction['Body'].read().decode("ascii")
print(format_box(f"Predictions from endpoint '{endpoint_name}':\n{prediction}"))