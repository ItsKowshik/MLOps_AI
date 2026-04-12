# Low Level Design

**Endpoint 1: /predict**

    - Method: POST

    - Input: Multi-part form data (Image file).

    - Output: {"prediction": "defective/ok", "confidence": float, "timestamp": string}

**Endpoint 2: /metrics**

    - Method: GET

    - Output: Plain text (Prometheus format) containing latency and error rates.