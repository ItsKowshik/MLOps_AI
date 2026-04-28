import streamlit as st
import requests
from PIL import Image
import io
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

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

# --- NEW: TABBED LAYOUT ---
tab_inference, tab_eda = st.tabs(["⚡ Live Inference", "📊 Exploratory Data Analysis"])

# --- TAB 1: EXISTING INFERENCE CODE ---
with tab_inference:
    st.subheader("Model Inference")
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

with tab_eda:
    st.subheader("Dataset Insights")
    st.markdown("Visualizations based on the training data to detect class imbalance and data drift parameters.")
    
    # Check if the training script has generated the summary file
    eda_file_path = "outputs/eda_summary.csv" 
    
    if os.path.exists(eda_file_path):
        @st.cache_data
        def load_eda_data():
            return pd.read_csv(eda_file_path)
            
        df = load_eda_data()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Class Imbalance Check**")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.countplot(data=df, x='class_label', palette='viridis', ax=ax)
            ax.set_ylabel("Number of Images")
            ax.set_xlabel("Defect Class")
            st.pyplot(fig)
            
        with col2:
            st.markdown("**Pixel Brightness Distribution**")
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            sns.histplot(df['mean_brightness'], bins=20, kde=True, color='skyblue', ax=ax2)
            ax2.set_xlabel("Mean Brightness (Normalized)")
            ax2.set_ylabel("Frequency")
            st.pyplot(fig2)
            
        st.info("💡 **Why monitor brightness?** If live factory images are significantly darker or brighter than this training distribution, it could indicate data drift and lead to false positives.")
    else:
        st.warning(f"EDA summary file not found at `{eda_file_path}`. Run `train.py` first to generate the dataset insights.")

st.divider()
st.caption("Graduate MLOps Project - Powered by PyTorch, TorchServe, and FastAPI.")