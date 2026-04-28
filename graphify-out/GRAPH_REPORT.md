# Graph Report - Pipeline_Project  (2026-04-28)

## Corpus Check
- 14 files · ~6,987,398 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 55 nodes · 51 edges · 10 communities detected
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 6 edges (avg confidence: 0.7)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]
- [[_COMMUNITY_Community 9|Community 9]]

## God Nodes (most connected - your core abstractions)
1. `SimpleCNN` - 7 edges
2. `DefectDetectionHandler` - 6 edges
3. `SimpleCNN` - 6 edges
4. `test_simple_cnn_initialization()` - 4 edges
5. `test_simple_cnn_forward_pass()` - 4 edges
6. `train()` - 4 edges
7. `SimpleCNN` - 3 edges
8. `test_predict_endpoint_rejects_non_image()` - 2 edges
9. `test_e2e_live_api()` - 2 edges
10. `test_fastapi_to_torchserve_integration()` - 2 edges

## Surprising Connections (you probably didn't know these)
- `test_simple_cnn_initialization()` --calls--> `SimpleCNN`  [INFERRED]
  tests/test_model.py → experiments/scripts/train.py
- `test_simple_cnn_forward_pass()` --calls--> `SimpleCNN`  [INFERRED]
  tests/test_model.py → experiments/scripts/train.py
- `Test if the model initializes without errors.` --uses--> `SimpleCNN`  [INFERRED]
  tests/test_model.py → api/models/cnn_model.py
- `Test if the model accepts the correct input shape and outputs the correct tensor` --uses--> `SimpleCNN`  [INFERRED]
  tests/test_model.py → api/models/cnn_model.py
- `test_simple_cnn_initialization()` --calls--> `SimpleCNN`  [INFERRED]
  tests/test_model.py → api/models/cnn_model.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.2
Nodes (5): BaseHandler, DefectDetectionHandler, Unpacks the HTTP payload and converts the image to a Tensor., Passes the tensor through the model., Formats the output into a readable JSON format.

### Community 1 - "Community 1"
Cohesion: 0.31
Nodes (5): SimpleCNN, Test if the model initializes without errors., Test if the model accepts the correct input shape and outputs the correct tensor, test_simple_cnn_forward_pass(), test_simple_cnn_initialization()

### Community 2 - "Community 2"
Cohesion: 0.43
Nodes (4): calculate_metrics(), generate_artifacts(), SimpleCNN, train()

### Community 3 - "Community 3"
Cohesion: 0.33
Nodes (4): health_check(), Liveness Probe: Tells Docker/Kubernetes that the API container      has started, Readiness Probe: Proves the API is actually ready to route traffic      by pingi, readiness_check()

### Community 4 - "Community 4"
Cohesion: 0.5
Nodes (1): SimpleCNN

### Community 5 - "Community 5"
Cohesion: 0.67
Nodes (2): Test that the API rejects files that are not images., test_predict_endpoint_rejects_non_image()

### Community 6 - "Community 6"
Cohesion: 0.67
Nodes (2): End-to-End test hitting the live Docker cluster.     WARNING: Ensure 'docker com, test_e2e_live_api()

### Community 7 - "Community 7"
Cohesion: 0.67
Nodes (2): Test that FastAPI correctly processes a successful TorchServe response., test_fastapi_to_torchserve_integration()

### Community 8 - "Community 8"
Cohesion: 1.0
Nodes (2): augment_dataset(), get_augmentation_pipeline()

### Community 9 - "Community 9"
Cohesion: 0.67
Nodes (2): preprocess_images(), Standardizes industrial images for the CNN model.     Includes error handling fo

## Knowledge Gaps
- **9 isolated node(s):** `Test that the API rejects files that are not images.`, `End-to-End test hitting the live Docker cluster.     WARNING: Ensure 'docker com`, `Test that FastAPI correctly processes a successful TorchServe response.`, `Standardizes industrial images for the CNN model.     Includes error handling fo`, `Liveness Probe: Tells Docker/Kubernetes that the API container      has started` (+4 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 4`** (4 nodes): `model.py`, `SimpleCNN`, `.forward()`, `.__init__()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 5`** (3 nodes): `Test that the API rejects files that are not images.`, `test_predict_endpoint_rejects_non_image()`, `test_api_unit.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 6`** (3 nodes): `End-to-End test hitting the live Docker cluster.     WARNING: Ensure 'docker com`, `test_e2e_live_api()`, `test_e2e.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 7`** (3 nodes): `Test that FastAPI correctly processes a successful TorchServe response.`, `test_fastapi_to_torchserve_integration()`, `test_integrations.py`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 8`** (3 nodes): `augment.py`, `augment_dataset()`, `get_augmentation_pipeline()`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 9`** (3 nodes): `preprocess.py`, `preprocess_images()`, `Standardizes industrial images for the CNN model.     Includes error handling fo`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `SimpleCNN` connect `Community 2` to `Community 1`?**
  _High betweenness centrality (0.044) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `SimpleCNN` (e.g. with `Test if the model initializes without errors.` and `Test if the model accepts the correct input shape and outputs the correct tensor`) actually correct?**
  _`SimpleCNN` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `SimpleCNN` (e.g. with `test_simple_cnn_initialization()` and `test_simple_cnn_forward_pass()`) actually correct?**
  _`SimpleCNN` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `test_simple_cnn_initialization()` (e.g. with `SimpleCNN` and `SimpleCNN`) actually correct?**
  _`test_simple_cnn_initialization()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `test_simple_cnn_forward_pass()` (e.g. with `SimpleCNN` and `SimpleCNN`) actually correct?**
  _`test_simple_cnn_forward_pass()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Test that the API rejects files that are not images.`, `End-to-End test hitting the live Docker cluster.     WARNING: Ensure 'docker com`, `Test that FastAPI correctly processes a successful TorchServe response.` to the rest of the system?**
  _9 weakly-connected nodes found - possible documentation gaps or missing edges._