import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os
import base64

# Page configuration
st.set_page_config(
    page_title="TB Prediction AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        text-align: center;
        padding-bottom: 10px;
        background: -webkit-linear-gradient(45deg, #2563EB, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        text-align: center;
        color: #64748B;
        font-size: 1.2rem;
        margin-bottom: 40px;
    }
    
    /* Result Cards */
    .prediction-card-tb {
        background-color: rgba(254, 242, 242, 0.8);
        border-left: 6px solid #EF4444;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1), 0 4px 6px -2px rgba(0,0,0,0.05);
        margin-top: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }
    .prediction-card-normal {
        background-color: rgba(240, 253, 244, 0.8);
        border-left: 6px solid #22C55E;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1), 0 4px 6px -2px rgba(0,0,0,0.05);
        margin-top: 20px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
    }
    
    /* Image container */
    [data-testid="stImage"] img {
        border-radius: 12px;
        box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
        transition: transform 0.3s ease;
    }
    [data-testid="stImage"] img:hover {
        transform: scale(1.02);
    }
    
    /* Progress bar customization */
    .stProgress .st-bo {
        background-color: #3B82F6;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("<h1 class='main-header'>Tuberculosis (TB) Detection AI 🫁</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Upload a Chest X-Ray image to detect signs of Tuberculosis using an advanced ResNet50 Deep Learning model.</p>", unsafe_allow_html=True)

@tf.keras.utils.register_keras_serializable()
def force_grayscale_fn(image):
    gray = tf.image.rgb_to_grayscale(image)
    return tf.image.grayscale_to_rgb(gray)

@st.cache_resource(show_spinner="Loading Deep Learning Model... This might take a moment.")
def load_model():
    model_path = "model_combined_v2.keras"
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path, custom_objects={'force_grayscale_fn': force_grayscale_fn})
    return None

def preprocess_image(img):
    # Convert PIL Image to array and resize
    img = img.resize((224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)

    # Preprocessing equivalent to the notebook
    # Assumes input can be RGB or Grayscale. Force to RGB space first.
    if x.shape[-1] == 1:
        x = tf.image.grayscale_to_rgb(tf.convert_to_tensor(x))
        
    x = tf.image.rgb_to_grayscale(x) 
    x = tf.image.grayscale_to_rgb(x)
    
    # Resnet preprocess input
    x = tf.keras.applications.resnet.preprocess_input(x)
    return x

model = load_model()

if model is None:
    st.error("Model file not found! Please ensure 'model_combined_v2.keras' is in the project directory.")
else:
    # Two-column layout with some spacing
    col1, spacer, col2 = st.columns([1, 0.1, 1.2])

    with col1:
        st.markdown("### 📤 1. Upload X-Ray Image")
        st.markdown("Please provide a clear frontal chest X-Ray image.")
        uploaded_file = st.file_uploader("Choose a file", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        
        if uploaded_file is not None:
            # Display uploaded image with animation/shadow
            img = Image.open(uploaded_file)
            st.image(img, caption="Uploaded Chest X-Ray", use_container_width=True)

    with col2:
        st.markdown("### 🔬 2. Analysis Results")
        if uploaded_file is not None:
            with st.spinner("Analyzing image features..."):
                try:
                    # Convert image for model (ensure it's RGB mode)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        
                    processed_img = preprocess_image(img)
                    
                    # Predict
                    pred_prob = model.predict(processed_img, verbose=0)[0][0]
                    confidence = float(pred_prob)
                    
                    if confidence > 0.5:
                        result_text = "Tuberculosis Detected"
                        confidence_display = confidence * 100
                        st.markdown(f"""
                        <div class="prediction-card-tb">
                            <h2 style="color: #EF4444; margin-top: 0; font-weight: 700;">⚠️ {result_text}</h2>
                            <p style="font-size: 1.15rem; color: #7F1D1D; margin-bottom: 0;">The model indicates signs of Tuberculosis.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(f"**Confidence Score:** `{confidence_display:.2f}%`")
                        st.progress(confidence)
                    else:
                        result_text = "Normal (No TB Detected)"
                        confidence_display = (1.0 - confidence) * 100
                        st.markdown(f"""
                        <div class="prediction-card-normal">
                            <h2 style="color: #22C55E; margin-top: 0; font-weight: 700;">✅ {result_text}</h2>
                            <p style="font-size: 1.15rem; color: #14532D; margin-bottom: 0;">The model indicates a normal chest X-Ray.</p>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(f"**Confidence Score:** `{confidence_display:.2f}%`")
                        st.progress(1.0 - confidence)
                    
                    st.divider()
                    st.info("ℹ️ **Disclaimer:** This tool is for educational and demonstrational purposes. It is powered by an AI model and is not a substitute for professional medical diagnosis or consultation.")

                except Exception as e:
                    st.error(f"Error during prediction: {e}")
        else:
            st.info("👈 Upload an image on the left to see the analysis results here.")
            
    # Sidebar with info
    with st.sidebar:
        # Developer Profile Section
        st.markdown("<h3 style='text-align: center; color: #1E3A8A;'>👨‍💻 About Developer</h3>", unsafe_allow_html=True)
        
        photo_path = os.path.join("images", "Mukhpal_pic.jpeg")
        if os.path.exists(photo_path):
            with open(photo_path, "rb") as f:
                img_data = f.read()
            img_b64 = base64.b64encode(img_data).decode()
            st.markdown(
                f'''
                <div style="display: flex; justify-content: center; margin-bottom: 20px;">
                    <div style="width: 140px; height: 140px; border-radius: 50%; padding: 4px; background: linear-gradient(135deg, #3B82F6, #10B981); box-shadow: 0 10px 15px -3px rgba(0,0,0,0.15);">
                        <img src="data:image/jpeg;base64,{img_b64}" 
                             style="width: 100%; height: 100%; border-radius: 50%; object-fit: cover; object-position: center 15%; border: 3px solid white;">
                    </div>
                </div>
                ''',
                unsafe_allow_html=True
            )
            
        st.markdown("""
        <div style="text-align: center;">
            <h4 style="margin: 0;">Mukhpal</h4>
            <p style="color: #64748B; font-size: 0.95rem; margin-top: 5px;">
                Passionate developer leveraging Deep Learning to build impactful healthcare solutions.
            </p>
            <a href="https://github.com/Mukhpal664" target="_blank" style="text-decoration: none;">
                <img src="https://img.shields.io/badge/GitHub-Profile-blue?style=for-the-badge&logo=github">
            </a>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        st.header("🔬 About the Model")
        st.markdown("""
        This AI application uses a deep learning model to classify chest X-Rays.
        
        **Model Architecture:**
        - **Base Model:** ResNet50 (pre-trained on ImageNet)
        - **Input Size:** 224x224 pixels
        - **Classes:** Normal (0), Tuberculosis (1)
        
        **Preprocessing:**
        The model processes the image by forcing it into grayscale to remove color artifacts, and then back to 3-channel RGB before passing it through the ResNet50 architecture.
        """)
        st.divider()
        st.caption("Built with Streamlit and TensorFlow.")
