"""Streamlit portfolio interface for the MRI classifier."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image

from mri_classifier.inference import MRIPredictor
from mri_classifier.ui import open_uploaded_image

DEFAULT_MODEL = "artifacts/checkpoints/best_model.pt"


@st.cache_resource(show_spinner=False)
def load_predictor(model_path: str) -> MRIPredictor:
    return MRIPredictor(model_path)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    image_array = np.asarray(image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0])), dtype=float) / 255
    colorized = plt.colormaps["jet"](heatmap)[..., :3]
    blended = 0.58 * image_array + 0.42 * colorized
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


def main() -> None:
    st.set_page_config(page_title="MRI Brain Scan Classifier", page_icon="🧠", layout="wide")
    st.title("🧠 MRI Brain Tumor Classifier")
    st.caption("An end-to-end deep-learning portfolio demo built with PyTorch, EfficientNet, Grad-CAM, and Streamlit.")
    st.warning("Educational demo only — not for medical diagnosis, treatment, or clinical decision-making.", icon="⚠️")

    model_path = Path(os.environ.get("MRI_MODEL_PATH", DEFAULT_MODEL))
    if not model_path.is_file():
        st.info(
            "No trained checkpoint found. Run the download script or train a model, then reload this page."
        )
        st.code("python scripts/download_demo_model.py\n# or train your own:\npython -m mri_classifier.train --config configs/train.json")
        return

    uploaded = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if uploaded is None:
        st.markdown("Upload an MRI scan to see class probabilities and a Grad-CAM attention map.")
        return

    image = open_uploaded_image(uploaded)
    if image is None:
        st.error("This file could not be read as an image. Please upload a valid MRI image file.")
        return
    try:
        predictor = load_predictor(str(model_path))
    except Exception as error:
        st.error("The trained model checkpoint could not be loaded. Train a model, then reload this page.")
        st.code("python -m mri_classifier.train --config configs/train.json")
        st.caption(f"Details: {error}")
        return
    with st.spinner("Analyzing scan..."):
        prediction = predictor.predict(image)
        heatmap = predictor.gradcam(image)

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Uploaded scan", width="stretch")
    with right:
        st.image(overlay_heatmap(image, heatmap), caption="Grad-CAM attention overlay", width="stretch")

    st.subheader(f"Prediction: {prediction.label.replace('_', ' ').title()}")
    st.metric("Model confidence", f"{prediction.confidence:.1%}")
    st.bar_chart({label: score for label, score in prediction.probabilities.items()}, horizontal=True)
    st.caption("The heatmap indicates regions that most influenced this model prediction. It is an explanation aid, not evidence of disease location.")


def require_streamlit_session() -> None:
    """Give a clear command when the UI is started as a plain Python script."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        raise SystemExit("This is a Streamlit app. Start it with: streamlit run app.py")


if __name__ == "__main__":
    require_streamlit_session()
    main()
