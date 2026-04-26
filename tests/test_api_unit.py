from fastapi.testclient import TestClient
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api.main import app

# Create a dummy client to interact with the API
client = TestClient(app)

def test_predict_endpoint_rejects_non_image():
    """Test that the API rejects files that are not images."""
    
    # Create a fake text file
    fake_file_content = b"This is not an image."
    
    # Send a POST request to /predict simulating a text file upload
    response = client.post(
        "/predict",
        files={"file": ("fake_image.txt", fake_file_content, "text/plain")}
    )
    
    # We expect a 400 Bad Request error
    assert response.status_code == 400
    
    # We expect the specific error message defined in your main.py
    assert response.json()["detail"] == "Invalid file type. Please upload an image."