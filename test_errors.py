import requests

url = "http://localhost:8000/predict"
# Create a fake text file in memory
files = {'file': ('test.txt', 'This is not an image data', 'text/plain')}

print("Sending 50 bad requests to trigger the error plot...")
for i in range(50):
    response = requests.post(url, files=files)
    print(f"Request {i+1}: Status {response.status_code}")