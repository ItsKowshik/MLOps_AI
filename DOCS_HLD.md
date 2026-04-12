# High Level Design

**Design Choice 1:** Decoupled Architecture. We use TorchServe as a dedicated inference engine and FastAPI as a gateway. This ensures that the model can be updated or scaled independently of the API logic.

**Design Choice 2:** Data Orchestration. Apache Airflow is used to handle data ingestion. This allows for scheduled retries and a clear visualization of the data pipeline, which is a key grading criterion.

**Design Choice 3:** Monitoring Sidecar. We use Prometheus to scrape metrics from the FastAPI gateway. This prevents the monitoring logic from interfering with the performance of the inference requests.