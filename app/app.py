import streamlit as st
import requests
from PIL import Image
import io

# 1. Page Configuration
st.set_page_config(
    page_title="Industrial Defect Detector",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Casting Defect Detection")
st.markdown("""
Upload a top-down image of a casting part to detect manufacturing defects in real-time.
This system is powered by a **Decoupled TorchServe Backend**.
""")

# 2. Sidebar Status
st.sidebar.header("System Status")
backend_url = "http://fastapi-gateway:8000/predict"

try:
    # Quick health check
    response = requests.get("http://fastapi-gateway:8000/docs", timeout=1)
    st.sidebar.success("API Gateway: Online")
except:
    st.sidebar.error("API Gateway: Offline")

# 3. File Uploader
uploaded_file = st.file_uploader("Choose a casting image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    if st.button("Analyze Part"):
        with st.spinner("Analyzing..."):
            # Convert image to bytes for the API request
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format=image.format if image.format else "JPEG")
            img_byte_arr = img_byte_arr.getvalue()

            files = {"file": (uploaded_file.name, img_byte_arr, uploaded_file.type)}

            try:
                # Send to FastAPI Gateway
                res = requests.post(backend_url, files=files)
                res.raise_for_status()
                data = res.json()
                
                # Parse results from TorchServe response
                # Note: TorchServe returns a list of results
                prediction = data["result"]["prediction"]
                confidence = data["result"]["confidence"]

                # 4. Display Results
                st.divider()
                if prediction == "defective":
                    st.error(f"### Result: **DEFECTIVE**")
                else:
                    st.success(f"### Result: **OK**")
                
                st.metric(label="Confidence Score", value=f"{confidence * 100:.2f}%")
                
            except Exception as e:
                import traceback
                st.error(f"Error connecting to backend: {str(e)}")
                st.expander("Show Technical Traceback").code(traceback.format_exc())

st.divider()
st.caption("Graduate MLOps Project - Powered by PyTorch, TorchServe, and FastAPI.")