import requests
import io
from PIL import Image

def test_e2e_live_api():
    """
    End-to-End test hitting the live Docker cluster.
    WARNING: Ensure 'docker compose up' is running before executing this test!
    """
    # This is the actual port exposed by your Docker container
    url = "http://localhost:8000/predict"

    # 1. Dynamically create a valid dummy image in memory so we don't rely on local file paths
    # We will make a simple 224x224 solid gray square
    image = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()

    files = {"file": ("e2e_test_image.jpg", img_byte_arr, "image/jpeg")}

    # 2. Fire the request at the live server
    try:
        response = requests.post(url, files=files)
    except requests.exceptions.ConnectionError:
        # If this fails, the server isn't running
        assert False, "E2E Test Failed: Could not connect to localhost:8000. Is Docker running?"

    # 3. Assertions
    assert response.status_code == 200, f"Expected 200 OK, got {response.status_code}. Error: {response.text}"
    
    data = response.json()
    assert data["status"] == "success"
    assert "prediction" in data["result"]
    assert "confidence" in data["result"]
    
    # We expect confidence to be a float between 0 and 1
    assert 0.0 <= data["result"]["confidence"] <= 1.0