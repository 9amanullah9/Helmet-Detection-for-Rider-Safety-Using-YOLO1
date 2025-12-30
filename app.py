import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page Config
st.set_page_config(page_title="Helmet Detection App", page_icon="👷")

st.title("👷 YOLO Helmet Detection")
st.write("Upload an image to detect if workers are wearing helmets, heads (no helmet), or persons.")

# --- Sidebar for Model Selection ---
st.sidebar.header("Model Settings")
model_source = st.sidebar.radio("Select Model Source", ["Use local 'best.pt'", "Upload .pt file"])

model = None

# Logic to load the model
try:
    if model_source == "Use local 'best.pt'":
        # Assumes best.pt is in the same folder as this script
        try:
            model = YOLO('best.pt')
            st.sidebar.success("Loaded 'best.pt' successfully!")
        except Exception as e:
            st.sidebar.error("Could not find 'best.pt'. Please place it in the same directory or select 'Upload .pt file'.")
            
    elif model_source == "Upload .pt file":
        model_file = st.sidebar.file_uploader("Upload your trained .pt file", type=['pt'])
        if model_file is not None:
            # Save the uploaded file temporarily to load it
            with open("temp_model.pt", "wb") as f:
                f.write(model_file.getbuffer())
            model = YOLO("temp_model.pt")
            st.sidebar.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- Main Image Upload ---
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded_file is not None and model is not None:
    # 1. Display Original Image
    image = Image.open(uploaded_file)
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    # 2. Run Inference
    if st.button("Detect Helmets"):
        with st.spinner('Analyzing...'):
            try:
                # Perform prediction
                results = model.predict(image, conf=0.25)
                
                # Plot the results on the image (returns a BGR numpy array)
                res_plotted = results[0].plot()
                
                # Convert BGR to RGB for Streamlit display
                res_plotted_rgb = res_plotted[:, :, ::-1]
                
                # 3. Display Result
                st.subheader("Detection Result")
                st.image(res_plotted_rgb, caption="Detected Objects", use_container_width=True)
                
                # Optional: Show detection stats
                st.success("Detection Complete!")
                
                # Show counts of classes
                boxes = results[0].boxes
                if len(boxes) > 0:
                    class_names = model.names
                    detected_classes = [class_names[int(cls)] for cls in boxes.cls]
                    
                    st.write("### Detected Counts:")
                    counts = {i:detected_classes.count(i) for i in set(detected_classes)}
                    for k, v in counts.items():
                        st.write(f"- **{k.capitalize()}**: {v}")
                else:
                    st.warning("No objects detected.")
                    
            except Exception as e:
                st.error(f"Error during detection: {e}")

elif uploaded_file is not None and model is None:
    st.warning("Please load a model in the sidebar first!")