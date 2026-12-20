
import streamlit as st
import cv2

from PIL import Image
from src.inference import load_patchcore, detect_defects
from src.visualization import create_defect_overlay


# Page configuration
st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🔍",
    layout="wide"
)


# Cache the loaded model
@st.cache_resource
def initialize_model():
    return load_patchcore()


# Sidebar
st.sidebar.header("Model Information")
st.sidebar.write("Model: PatchCore")
st.sidebar.write("Backbone: ResNet18")
st.sidebar.write("Framework: PyTorch")

st.sidebar.divider()

st.sidebar.header("Dataset Information")
st.sidebar.write("Dataset: MVTec AD")
st.sidebar.write("Category: Bottle")
st.sidebar.write("Training images: 209")
st.sidebar.write("Test images: 83")
st.sidebar.write("Ground truth masks: 63")


# Main page
st.title("Industrial Defect Detection")
st.caption("Pattern Recognition — Project #8")

st.write(
    "Manufacturing defect detection and localization "
    "using defect-free training images."
)

inspection, ground_truth = st.tabs([
    "AI Inspection",
    "Ground Truth Visualization"
])


# Automatic defect detection
with inspection:

    uploaded_file = st.file_uploader(
        "Upload a bottle image",
        type=["png", "jpg", "jpeg"],
        key="inspection_image"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded image",
            width=300
        )

        if st.button("Analyze Image", type="primary"):

            with st.spinner("Analyzing bottle..."):

                model, memory_bank, transform, device = (
                    initialize_model()
                )

                original, heatmap, overlay, score = (
                    detect_defects(
                        image,
                        model,
                        memory_bank,
                        transform,
                        device
                    )
                )

            st.success("Analysis completed.")

            st.metric("Anomaly Score", f"{score:.4f}")
            st.caption("Higher scores indicate stronger anomalies.")

            # Convert grayscale heatmap into colors
            colored_heatmap = cv2.applyColorMap(
                heatmap, cv2.COLORMAP_JET
            )

            colored_heatmap = cv2.cvtColor(
                colored_heatmap, cv2.COLOR_BGR2RGB
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.image(original, caption="Original Image")

            with col2:
                st.image(
                    colored_heatmap,
                    caption="Anomaly Heatmap"
                )

            with col3:
                st.image(
                    overlay,
                    caption="Defect Localization"
                )


# Ground truth visualization
with ground_truth:

    st.info("Reference masks from the dataset, not AI predictions.")

    reference_image = st.file_uploader(
        "Upload reference image",
        type=["png", "jpg", "jpeg"],
        key="reference_image"
    )

    reference_mask = st.file_uploader(
        "Upload ground truth mask",
        type=["png"],
        key="reference_mask"
    )

    if reference_image is not None and reference_mask is not None:

        image = Image.open(reference_image).convert("RGB")
        mask = Image.open(reference_mask).convert("L")

        if image.size != mask.size:
            st.error("Image and mask dimensions must match.")

        else:
            alpha = st.slider(
                "Overlay opacity",
                0.0, 1.0, 0.5
            )

            overlay = create_defect_overlay(
                image, mask, alpha
            )

            col1, col2, col3 = st.columns(3)

            col1.image(image, caption="Original Image")
            col2.image(mask, caption="Ground Truth Mask")
            col3.image(overlay, caption="Defect Overlay")
