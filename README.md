# Overview {#overview .unnumbered}

This repository contains a fully automated, production-ready Machine
Learning Operations (MLOps) pipeline for detecting manufacturing defects
in industrial castings. The system utilizes a Convolutional Neural
Network (CNN) managed through a strict CI/CD lifecycle.

The architecture strictly adheres to the principle of **loose
coupling**, separating the User Interface (Streamlit) from the Inference
Engine (TorchServe) via an API Gateway (FastAPI).

# Key Features {#key-features .unnumbered}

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

# Repository Structure {#repository-structure .unnumbered}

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

# Prerequisites {#prerequisites .unnumbered}

To run this project locally, ensure you have the following installed:

-   **Docker** and **Docker Compose**

-   **Python 3.9+** (for local training execution)

-   *Note: Ensure Port 8000, 8080, 8501, 5000, and 3000 are available on
    your host machine.*

# Quick Start Guide {#quick-start-guide .unnumbered}

## 1. Train the Model {#train-the-model .unnumbered}

Begin by executing the training script. This script will train the
model, log the run to MLflow, and automatically trigger the `deploy.py`
script to package the weights into the `model_store`.

``` {.bash language="bash"}
python experiments/scripts/train.py
```

## 2. Launch the Infrastructure {#launch-the-infrastructure .unnumbered}

Once the `.mar` file is generated, launch the entire microservices stack
using Docker:

``` {.bash language="bash"}
docker compose up -d
```

## 3. Access the Services {#access-the-services .unnumbered}

Navigate to the following URLs in your browser:

-   **Frontend UI (Streamlit):** <http://localhost:8501>

-   **Experiment Tracking (MLflow):** <http://localhost:5000>

-   **API Gateway Docs (FastAPI):** <http://localhost:8000/docs>

-   **System Monitoring (Grafana):** <http://localhost:3000>

# Codebase Visualization {#codebase-visualization .unnumbered}

This repository includes an interactive dependency and flow graph
generated via code analysis. Open `graph.html` in any modern browser to
explore the node relationships between the `SimpleCNN` architecture, the
`DefectDetectionHandler`, and the integration test suites. See
`GRAPH_REPORT.md` for automated community detection and code clustering
insights.

# AI Assistance Disclosure {#ai-assistance-disclosure .unnumbered}

Generative AI (Google Gemini) was utilized during the development of
this project to assist with troubleshooting Docker environment
configurations, structuring LaTeX documentation, and refining the custom
deployment orchestration logic. All AI-generated suggestions were
carefully reviewed, tested, and modified to fit the specific hardware
constraints and architectural requirements of this pipeline.

# License & Acknowledgements {#license-acknowledgements .unnumbered}

This project was developed as a demonstration of advanced MLOps
methodologies, focusing on on-premise hardware constraints and
event-driven automation architectures.
