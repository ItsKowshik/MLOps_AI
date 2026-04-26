from fastapi.testclient import TestClient
from unittest.mock import patch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from api.main import app

# Create a testing client
client = TestClient(app)

# @patch intercepts the 'requests.post' call inside main.py so it doesn't actually try to reach Docker
@patch("api.main.requests.post")
def test_fastapi_to_torchserve_integration(mock_post):
    """Test that FastAPI correctly processes a successful TorchServe response."""
    
    # 1. Define the "Fake" response we expect TorchServe to send back
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {
        "prediction": "defective",
        "confidence": 0.985
    }

    # 2. Create a dummy valid image file upload
    dummy_image_bytes = b"fake_image_data_for_testing"
    
    # 3. Fire the request at the FastAPI endpoint
    response = client.post(
        "/predict",
        files={"file": ("test_casting.jpg", dummy_image_bytes, "image/jpeg")}
    )

    # 4. Assertions to prove the integration works
    assert response.status_code == 200
    json_response = response.json()
    assert json_response["status"] == "success"
    assert json_response["filename"] == "test_casting.jpg"
    assert "result" in json_response
    assert json_response["result"]["prediction"] == "defective"
    assert json_response["result"]["confidence"] == 0.985