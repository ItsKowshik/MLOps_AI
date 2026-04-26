from fastapi import FastAPI, UploadFile, File, HTTPException, Response, status
import requests
import uvicorn
import logging
import io
import numpy as np
from PIL import Image
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Histogram

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

app = FastAPI(
    title="Industrial Defect Detection API",
    description="API Gateway routing requests to the TorchServe backend.",
    version="1.0"
)

# --- DATA DRIFT METRIC ---
# Histogram to track the mean pixel brightness of incoming images
IMAGE_BRIGHTNESS = Histogram(
    'incoming_image_brightness',
    'Tracks the mean pixel brightness of live incoming images to detect data drift',
    buckets=[0, 50, 100, 128, 150, 200, 255] # 128 acts as our theoretical baseline
)

Instrumentator().instrument(app).expose(app)

# The URL of your local TorchServe instance
TORCHSERVE_URL = "http://torchserve:8080/predictions/defect_model"

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    logging.info(f"Received file: {file.filename} (Type: {file.content_type})")
    
    # 1. Input Validation
    if not file.content_type.startswith("image/"):
        logging.error("Rejected non-image upload.")
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    # 2. Read the image bytes
    image_bytes = await file.read()

    # 3. Data Drift Tracking
    try:
        # Open image, convert to grayscale ('L'), calculate mean brightness
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        mean_brightness = np.mean(np.array(img))
        
        # Log it to Prometheus
        IMAGE_BRIGHTNESS.observe(mean_brightness)
        logging.info(f"Drift metric recorded - Mean brightness: {mean_brightness:.2f}")
    except Exception as e:
        logging.error(f"Failed to calculate drift metrics: {e}")

    # 4. Forward to the Decoupled Inference Engine (TorchServe)
    try:
        logging.info("Forwarding to TorchServe engine...")
        response = requests.post(TORCHSERVE_URL, data=image_bytes)
        response.raise_for_status() 
    except requests.exceptions.RequestException as e:
        logging.error(f"Backend offline or failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Inference backend is currently unreachable.")

    # 5. Return the parsed JSON to the user
    result = response.json()
    logging.info(f"Prediction successful: {result}")
    
    return {"status": "success", "filename": file.filename, "result": result}


@app.get("/health", tags=["Orchestration"])
async def health_check():
    """
    Liveness Probe: Tells Docker/Kubernetes that the API container 
    has started successfully and is running without fatal errors.
    """
    return {"status": "ok", "service": "fastapi-gateway"}

@app.get("/ready", tags=["Orchestration"])
async def readiness_check(response: Response):
    """
    Readiness Probe: Proves the API is actually ready to route traffic 
    by pinging the TorchServe backend. If TorchServe is down, this 
    returns a 503 error, preventing traffic from being sent to a dead model.
    """
    try:
        # Pinging TorchServe's built-in health endpoint using the Docker service name
        ts_response = requests.get("http://torchserve:8080/ping", timeout=2)
        
        if ts_response.status_code == 200:
            return {
                "status": "ready", 
                "inference_engine": "online",
                "message": "Gateway is ready to accept predictions."
            }
        else:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {"status": "unavailable", "inference_engine": "starting up or failing"}
            
    except requests.exceptions.RequestException:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "unavailable", "inference_engine": "unreachable"}

if __name__ == "__main__":
    # Run the gateway on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)