import os
import subprocess
import mlflow
from mlflow.tracking import MlflowClient

# Configuration
MLFLOW_URI = "http://localhost:5000"
EXPERIMENT_NAME = "Industrial_Defect_Detection"
MODEL_NAME = "defect_model"
MODEL_STORE = "./model_store" # Ensure this matches your docker-compose volume

def deploy():
    print("🚀 Starting Automatic Deployment...")
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = MlflowClient()
    # Ensure the export directory exists before archiving
    if not os.path.exists(MODEL_STORE):
        os.makedirs(MODEL_STORE)

    # 1. Find the latest successful run
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    runs = client.search_runs(experiment.experiment_id, order_by=["attributes.start_time DESC"])
    
    if not runs:
        print("❌ No runs found in MLflow. Train the model first!")
        return

    latest_run_id = runs[0].info.run_id
    print(f"✅ Found latest run: {latest_run_id}")

    # 2. Download the weights from the MLflow Proxy
    print("📥 Downloading newest weights...")
    local_weights_path = mlflow.artifacts.download_artifacts(
        run_id=latest_run_id, 
        artifact_path="model_weights.pkl",
        dst_path="."
    )

    # 3. Create the .mar file (The Archiver)
    print("📦 Packaging Model Archive (.mar)...")
    # Inside deploy.py
    archiver_cmd = [
        "torch-model-archiver",
        "--model-name", MODEL_NAME,
        "--version", "1.0",
        "--model-file", "api/model.py", 
        "--serialized-file", "model_weights.pkl",
        "--handler", "api/models/handler.py",  # <--- Change this line
        "--export-path", MODEL_STORE,
        "-f"
    ]
    
    subprocess.run(archiver_cmd, check=True)
    print(f"✅ New .mar file saved to {MODEL_STORE}")

    # 4. Refresh TorchServe (The simplest robust way)
    print("🔄 Restarting Inference Engine...")
    subprocess.run(["docker", "compose", "restart", "torchserve"], check=True)
    print("🎉 Deployment Complete! Your new model is now LIVE.")

if __name__ == "__main__":
    deploy()