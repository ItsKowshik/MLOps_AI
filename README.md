
# DA5402 - Final Project
## Kowshik Arko Dey(ID25M803)

# Overview

This repository contains a fully automated, production-ready Machine
Learning Operations (MLOps) pipeline for detecting manufacturing defects
in industrial castings. The system utilizes a Convolutional Neural
Network (CNN) managed through a strict CI/CD lifecycle.

The architecture strictly adheres to the principle of **loose
coupling**, separating the User Interface (Streamlit) from the Inference
Engine (TorchServe) via an API Gateway (FastAPI).

# Key Features

-   **Automated Training & Tracking:** `train.py` automatically logs
    hyperparameters, metrics, and artifacts to **MLflow**.

-   **Event-Driven CI/CD:** A custom orchestrator (`deploy.py`)
    automatically fetches the best performing weights from MLflow and
    packages them into a TorchServe Archive (`.mar`).

-   **Industrial Serving:** Inference is powered by **TorchServe**,
    capable of dynamic batching.

-   **Microservices Architecture:** Fully containerized deployment using
    `docker-compose`.

-   **Observability:** Near real-time monitoring of inference latency
    and API health via **Prometheus** and **Grafana**.

# Repository Structure

Below is the core structure of the repository:

``` {.bash language="bash"}
.
|-- api/                   # FastAPI Gateway and TorchServe Handlers
|   |-- main.py            # FastAPI application routing
|   |-- models/handler.py  # Custom Vision Handler for TorchServe
|-- app/                   # Streamlit Frontend UI
|   |-- app.py             # User-facing application
|-- experiments/           # Training and Data Engineering
|   |-- scripts/train.py   # CNN Training script
|-- data/                  # Ignored in Git (Local data directory)
|-- model_store/           # Ignored in Git (Stores generated .mar files)
|-- deploy.py              # Custom Continuous Deployment Orchestrator
|-- docker-compose.yml     # Infrastructure setup
|-- graph.html             # Interactive Codebase Graph Visualization
|-- GRAPH_REPORT.md        # Graphify Analysis Report
|-- README.tex             # This document
```

# Prerequisites 

To run this project locally, ensure you have the following installed:

-   **Docker** and **Docker Compose**

-   **Python 3.9+** (for local training execution)

-   *Note: Ensure Port 8000, 8080, 8501, 5000, and 3000 are available on
    your host machine.*


---

## Key Features
- **Decoupled Architecture:** Strict separation between the Streamlit Frontend, FastAPI Gateway, and TorchServe Inference Engine.
- **Automated CI/CD:** Zero-touch deployment using DVC for data versioning and a custom `deploy.py` orchestrator for hot-swapping PyTorch weights.
- **Proactive SRE Observability:** Integrated Prometheus Alertmanager to monitor SRE "Golden Signals" (Traffic, Latency, Errors) and dispatch SMTP email notifications for silent failures.
- **Integrated Data Analytics:** Built-in Exploratory Data Analysis (EDA) dashboard to monitor training class imbalances and environmental data drift (brightness distributions).

---

## Quick Start & Setup

### 1. Pre-requisites (Alerting Configuration)
To enable automated email alerts for system crashes, you must configure a sender email.
1. Open `alertmanager.yml`.
2. Replace the placeholder SMTP credentials with your actual Gmail address and a **16-character Google App Password**.
3. Replace the `to:` field with the email address where you wish to receive incident reports.

### 2. Bootstrapping the System
Start the entire infrastructure in detached mode:
```bash
docker compose up -d --build
```
### 3. Generating the Baseline Data (Required for EDA)
Before accessing the UI, run a single training epoch. This generates the model_weights.pkl for MLflow and the eda_summary.csv required by the frontend dashboard.
```python
python experiments/scripts/train.py --epochs 1
```

## Architecture & Ports

The system runs entirely via `docker-compose` on the following microservices:
* **Streamlit UI (Port 8501):** The operator-facing frontend (Live Inference & EDA Dashboard).
* **FastAPI Gateway (Port 8000):** The REST API reverse proxy and routing layer.
* **TorchServe Engine (Ports 8080/8081/8082):** The PyTorch inference engine (8080=Inference, 8081=Management, 8082=Metrics).
* **MLflow Tracking (Port 5000):** Centralized experiment and artifact tracking.
* **Prometheus (Port 9090):** Time-series metric scraper.
* **Grafana (Port 3000):** Real-time observability dashboard.
* **Alertmanager (Port 9093):** Proactive incident routing and SMTP notification engine.
* **Alertmanager (Port 9090/rules):** Prometheus alertmanager rules


## Using the Application (Streamlit UI)
Navigate to http://localhost:8501. The UI utilizes a dual-tab architecture:

- Tab 1:  Live Inference: The primary operator tool. Upload a .jpg or .png of a factory casting to receive an immediate OK or DEFECTIVE prediction along with model confidence scores.

- Tab 2:  Exploratory Data Analysis: The engineering dashboard. Displays baseline dataset metadata, including class distribution (to verify balanced training) and pixel brightness distribution (to establish a baseline for environmental data drift detection).

## SRE Observability & Testing Alerts

This project implements **Site Reliability Engineering (SRE)** principles.  
Rather than passively watching Grafana (`http://localhost:3000`), the system:

- 🔍 Actively monitors for failures  
- 📩 Dispatches alerts via **Alertmanager**

You can manually trigger these alerts to test the system's robustness.

---

## Test 1: Service Down (Catastrophic Crash)

Simulate an **Out-Of-Memory (OOM)** error or container crash:
```bash
    docker stop pipeline_project-torchserve-1
```
### Expected Behavior

- Open **Prometheus Alerts** → `http://localhost:9090/alerts`
- Within ~60 seconds:
  - `ServiceDown` alert turns  **FIRING**
-  A **critical system outage email** is sent to your inbox

###  Recovery
```bash
    docker start pipeline_project-torchserve-1  
```
---

## Test 2: High Error Velocity (Silent Failures)

Simulate corrupted data causing internal model crashes:

### Steps

1. Open **FastAPI Swagger UI** → `http://localhost:8000/docs`
2. Rapidly spam the `/predict` endpoint with:
   - Invalid file types (e.g., `.pdf`)
   - Corrupted input files  
   - Duration: ~60 seconds

### Expected Behavior

- HTTP `400/500` errors exceed threshold:
  
      > 0.1 errors/sec

-  Alertmanager triggers:
  - `HighErrorVelocity` alert
  - 📧 Notification sent to engineering team

---

## Test 3: Automated Pipeline Deployment (CI/CD)

Test the deployment orchestrator:

### Steps

1. Ensure the system is running  
2. Execute:
    ```python
    python deploy.py
    ```
###  Expected Behavior

The script will:

- Fetch latest model weights from **MLflow**
- Package a new `.mar` file
- Seamlessly restart the **TorchServe container**
- Use Docker Daemon directly (no manual `docker-compose` required)

---


# Reproducing the Project (Ground-Up Setup)

Because raw data and heavy model binaries are excluded from this
repository, follow these exact steps to rebuild the pipeline from a
fresh clone.

## Step 1: Clone and Environment Setup

Clone the repository and set up a local Python environment to run the
training scripts.

``` {.bash language="bash"}
git clone <your-repository-url>
cd Pipeline_Project

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install required local dependencies
pip install -r requirements_api.txt
```

## Step 2: Data Preparation 

Since the dataset is ignored in Git, you must manually supply the
training images.

1.  Create the data directory:
    `mkdir -p data/augmented/casting_512x512/ok/` and `.../def_front/`

2.  Place your industrial casting images into the respective `ok` and
    `defective` folders inside the `data/` directory so the training
    script can access them.

## Step 3: Model Training & Automated Packaging

**CRITICAL:** Do not start the Docker containers yet. TorchServe expects
a `.mar` file to exist in the `api/model_store/` directory, which
currently does not exist.

Run the training script to initiate the automated ML lifecycle. This
script will train the CNN, track the experiment in MLflow, and
automatically execute `deploy.py` to generate the `defect_model.mar`
archive.

``` {.bash language="bash"}
python experiments/scripts/train.py
```

## Step 4: Launch the Microservices Infrastructure

Once the `.mar` file is successfully compiled in the `model_store/`, you
can launch the fully decoupled production stack.

``` {.bash language="bash"}
docker compose up -d --build
```

---


# Codebase Visualization 

This repository includes an interactive dependency and flow graph
generated via code analysis. Open `graph.html` in any modern browser to
explore the node relationships between the `SimpleCNN` architecture, the
`DefectDetectionHandler`, and the integration test suites. See
`GRAPH_REPORT.md` for automated community detection and code clustering
insights.

---

# AI Assistance Disclosure 

Generative AI (Google Gemini) was utilized during the development of
this project to assist with troubleshooting Docker environment
configurations, structuring LaTeX documentation, and refining the custom
deployment orchestration logic. All AI-generated suggestions were
carefully reviewed, tested, and modified to fit the specific hardware
constraints and architectural requirements of this pipeline.

---

# License & Acknowledgements 

This project was developed as a demonstration of advanced MLOps
methodologies, focusing on on-premise hardware constraints and
event-driven automation architectures.

---

# Documentation & Reports
The documentation and reports and architectural diagrams are all in **documents/** directory

---

# Artifacts
The scrreenshots and artifcats are in the artifacts are all in **artifacts/** directory