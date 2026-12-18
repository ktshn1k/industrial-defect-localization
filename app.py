import streamlit as st
from PIL import Image
from PIL import Image
from src.visualization import create_defect_overlay

# Page configuration
st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🔍",
    layout="wide"
)

# Sidebar
st.sidebar.header("Settings")

selected_model = st.sidebar.selectbox(
    "Select model",
    ["CNN Autoencoder", "Transfer Learning"]
)

st.sidebar.divider()

st.sidebar.header("Dataset Information")
st.sidebar.write("Dataset: MVTec AD")
st.sidebar.write("Category: Bottle")
st.sidebar.write("Training images: 209")
st.sidebar.write("Test images: 83")
st.sidebar.write("Ground truth masks: 63")

# Main page
st.title("Industrial Defect Detection")
st.subheader("Pattern Recognition — Project #8")

st.write(
    "Manufacturing defect detection and localization "
    "using only defect-free training images."
)

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Upload a bottle image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width="stretch")

    with col2:
        st.subheader("Image Information")

        st.write("File name:", uploaded_file.name)
        st.write("Width:", image.width, "px")
        st.write("Height:", image.height, "px")
        st.write("Color mode:", image.mode)
        st.write("Selected model:", selected_model)

        if st.button("Analyze Image", type="primary"):
            st.info("Model integration is pending.")

else:
    st.info("Please upload a bottle image to begin.")
    st.divider()
st.subheader("Ground Truth Visualization")

st.info("Demo mode using ground truth masks, not AI predictions.")

mask_file = st.file_uploader(
    "Upload ground truth mask",
    type=["png"],
    key="ground_truth_mask"
)

if uploaded_file is not None and mask_file is not None:

    original = Image.open(uploaded_file).convert("RGB")
    mask = Image.open(mask_file).convert("L")

    if original.size != mask.size:
        st.error("Image and mask dimensions must match.")
    else:
        alpha = st.slider(
            "Overlay opacity",
            min_value=0.0,
            max_value=1.0,
            value=0.5
        )

        overlay = create_defect_overlay(
            original, mask, alpha
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(original, caption="Original Image")

        with col2:
            st.image(mask, caption="Ground Truth Mask")

        with col3:
            st.image(overlay, caption="Defect Overlay")