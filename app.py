"""Streamlit web app: upload a chest X-ray, get a prediction + Grad-CAM heatmap.

Run with:   streamlit run app.py
"""
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from gradcam import make_gradcam_heatmap, overlay_heatmap

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "pneumonia_model.keras"
SAMPLE_DIR = ROOT / "sample_images"
IMG_SIZE = 224
DEFAULT_THRESHOLD = 0.5

st.set_page_config(page_title="Chest X-ray Pneumonia Classifier", page_icon="🩻")
st.title("Chest X-ray Pneumonia Classifier")
st.caption("EfficientNetB0 (transfer learning) trained on PneumoniaMNIST, with Grad-CAM explanations.")
st.warning(
    "Research and education demo only. This is NOT a medical device and must not be "
    "used for diagnosis or treatment decisions."
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(image: Image.Image):
    """Same preprocessing as training: grayscale -> 224x224 -> 3 channels, values 0..255."""
    gray_arr = np.array(image.convert("L").resize((IMG_SIZE, IMG_SIZE)))
    batch = np.stack([gray_arr] * 3, axis=-1).astype("float32")[np.newaxis]
    return gray_arr, batch


if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `models/{MODEL_PATH.name}`. Train the model with the notebook "
        "first and put `pneumonia_model.keras` in the `models/` folder."
    )
    st.stop()

model = load_model()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, DEFAULT_THRESHOLD, 0.05,
        help="Lower = catch more pneumonia (higher sensitivity) but more false alarms.",
    )

# Input: either an upload or one of the bundled test images
samples = sorted(SAMPLE_DIR.glob("*.png")) if SAMPLE_DIR.exists() else []
uploaded = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
choice = None
if samples:
    choice = st.selectbox(
        "…or pick a test image",
        ["(none)"] + [p.name for p in samples],
    )

image = None
if uploaded is not None:
    image = Image.open(uploaded)
elif choice and choice != "(none)":
    image = Image.open(SAMPLE_DIR / choice)

if image is not None:
    gray_arr, batch = preprocess(image)

    prob = float(model.predict(batch, verbose=0)[0, 0])
    label = "Pneumonia" if prob >= threshold else "Normal"

    st.subheader(f"Prediction: {label}")
    st.metric("Pneumonia probability", f"{prob:.1%}", help=f"Threshold: {threshold:.2f}")
    st.progress(prob)

    heatmap = make_gradcam_heatmap(batch, model)
    overlay = overlay_heatmap(gray_arr, heatmap)

    col1, col2 = st.columns(2)
    col1.image(gray_arr, caption="Input X-ray", width="stretch")
    col2.image(overlay, caption="Grad-CAM: regions that raised the pneumonia score", width="stretch")

    with st.expander("How to read this"):
        st.write(
            "Red/yellow areas pushed the model towards 'Pneumonia'. "
            "If the hot spots sit outside the lungs (shoulders, abdomen, borders, devices), "
            "the model may be relying on shortcuts instead of real anatomy."
        )
