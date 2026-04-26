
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


# Quick Start Guide

## 1. Train the Model 

Begin by executing the training script. This script will train the
model, log the run to MLflow, and automatically trigger the `deploy.py`
script to package the weights into the `model_store`.

``` {.bash language="bash"}
python experiments/scripts/train.py
```

## 2. Launch the Infrastructure 

Once the `.mar` file is generated, launch the entire microservices stack
using Docker:

``` {.bash language="bash"}
docker compose up -d
```

## 3. Access the Services 

Navigate to the following URLs in your browser:

-   **Frontend UI (Streamlit):** <http://localhost:8501>

-   **Experiment Tracking (MLflow):** <http://localhost:5000>

-   **API Gateway Docs (FastAPI):** <http://localhost:8000/docs>

-   **System Monitoring (Grafana):** <http://localhost:3000>

# Codebase Visualization 

This repository includes an interactive dependency and flow graph
generated via code analysis. Open `graph.html` in any modern browser to
explore the node relationships between the `SimpleCNN` architecture, the
`DefectDetectionHandler`, and the integration test suites. See
`GRAPH_REPORT.md` for automated community detection and code clustering
insights.

# AI Assistance Disclosure 

Generative AI (Google Gemini) was utilized during the development of
this project to assist with troubleshooting Docker environment
configurations, structuring LaTeX documentation, and refining the custom
deployment orchestration logic. All AI-generated suggestions were
carefully reviewed, tested, and modified to fit the specific hardware
constraints and architectural requirements of this pipeline.

# License & Acknowledgements 

This project was developed as a demonstration of advanced MLOps
methodologies, focusing on on-premise hardware constraints and
event-driven automation architectures.


# Documentation & Reports
The documentation and reports and architectural diagrams are all in documents/ directory

# Artifacts
The scrreenshots and artifcats are in the artifacts are all in artifacts/ directory