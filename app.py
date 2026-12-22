
import hashlib
import pandas as pd
import streamlit as st
import cv2
import json

from PIL import Image
from pathlib import Path
from src.inference import load_patchcore, detect_defects
from src.visualization import create_defect_overlay
from src.feedback import save_feedback, FEEDBACK_FILE


# Application configuration
st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="🔍",
    layout="wide"
)

# Thresholds calibrated on held-out normal images
THRESHOLDS_FILE = Path("outputs/patchcore_thresholds.json")

if not THRESHOLDS_FILE.exists():
    st.error("Calibration results not found. Run src.calibrate_patchcore first.")
    st.stop()

with open(THRESHOLDS_FILE, "r", encoding="utf-8") as file:
    calibration = json.load(file)

THRESHOLD = float(calibration["image_threshold"])
PIXEL_THRESHOLD = float(calibration["pixel_threshold"])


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
st.sidebar.write("MVTec AD - Bottle")
st.sidebar.write("Normal image pool: 209")
st.sidebar.write("Training images: 167")
st.sidebar.write("Validation images: 42")
st.sidebar.write("Test images: 83")

st.sidebar.divider()

st.sidebar.header("Evaluation Results")
comparison = pd.read_csv("outputs/model_comparison.csv")

patchcore_metrics = comparison.loc[
    comparison["model"] == "PatchCore"
].iloc[0]

classification_metrics = pd.read_csv(
    "outputs/patchcore_classification_metrics.csv"
).iloc[0]

st.sidebar.metric(
    "Image AUROC",
    f'{patchcore_metrics["image_auroc"]:.2%}'
)

st.sidebar.metric(
    "Pixel AUROC",
    f'{patchcore_metrics["pixel_auroc"]:.2%}'
)

st.sidebar.metric(
    "Classification Accuracy",
    f'{classification_metrics["accuracy"]:.2%}'
)

st.sidebar.metric(
    "Image F1-score",
    f'{classification_metrics["f1_score"]:.2%}'
)

st.sidebar.warning(
    "Threshold calibrated on 42 held-out normal images."
)


# Main page
st.title("Industrial Defect Detection")
st.caption("Pattern Recognition - Project #8")

st.write(
    "Manufacturing defect detection and localization "
    "using defect-free training images."
)

inspection, ground_truth, history, tab4 = st.tabs([
    "AI Inspection",
    "Ground Truth Visualization",
    "Review History",
    "Model Comparison"
])


# TAB 1 - AI Inspection
with inspection:

    uploaded_file = st.file_uploader(
        "Upload a bottle image",
        type=["png", "jpg", "jpeg"],
        key="inspection_image"
    )

    if uploaded_file is None:
        st.session_state.pop("analysis", None)
        st.info("Upload an image to begin.")

    else:

        # Generate unique image identifier
        image_id = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        image = Image.open(uploaded_file).convert("RGB")

        # Remove previous results if the image changes
        previous = st.session_state.get("analysis")

        if previous is not None:
            if previous["image_id"] != image_id:
                st.session_state.pop("analysis", None)

        st.image(
            image,
            caption="Uploaded image",
            width=300
        )

        # Run AI analysis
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

                # Preserve the result in session state
                st.session_state["analysis"] = {
                    "image_id": image_id,
                    "filename": uploaded_file.name,
                    "original": original,
                    "heatmap": heatmap,
                    "overlay": overlay,
                    "score": float(score)
                }

        # Display saved analysis
        result = st.session_state.get("analysis")

        if result is not None:

            score = result["score"]

            prediction = (
                "Defective"
                if score > THRESHOLD
                else "Good"
            )

            st.success("Analysis completed.")

            col1, col2 = st.columns(2)

            col1.metric("Anomaly Score", f"{score:.4f}")
            col2.metric("Calibrated Threshold", f"{THRESHOLD:.6f}")

            if prediction == "Defective":
                st.error("Preliminary prediction: DEFECTIVE")
            else:
                st.success("Preliminary prediction: GOOD")

            st.caption(
            "The classification threshold was calibrated on "
            "42 held-out defect-free validation images."
)

            colored_heatmap = cv2.applyColorMap(
                result["heatmap"],
                cv2.COLORMAP_JET
            )

            colored_heatmap = cv2.cvtColor(
                colored_heatmap,
                cv2.COLOR_BGR2RGB
            )

            col1, col2, col3 = st.columns(3)

            col1.image(
                result["original"],
                caption="Original Image"
            )

            col2.image(
                colored_heatmap,
                caption="Anomaly Heatmap"
            )

            col3.image(
                result["overlay"],
                caption="Defect Localization"
            )

            # Human feedback
            st.divider()
            st.subheader("Human Review")

            with st.form(key=f"review_{image_id}"):

                actual_condition = st.selectbox(
                    "Actual bottle condition",
                    [
                        "Select condition",
                        "Good",
                        "Broken Large",
                        "Broken Small",
                        "Contamination",
                        "Other Defect"
                    ]
                )

                explanation = st.text_area(
                    "Explain your decision",
                    placeholder=(
                        "Describe the defect or explain "
                        "why the model was incorrect."
                    )
                )

                submitted = st.form_submit_button(
                    "Save Human Review"
                )

                if submitted:

                    if actual_condition == "Select condition":

                        st.warning(
                            "Please select the actual condition."
                        )

                    else:

                        record = save_feedback(
                            uploaded_file.name,
                            image_id,
                            score,
                            THRESHOLD,
                            actual_condition,
                            explanation
                        )

                        if record["correct"]:
                            st.success(
                                "Review saved. Correct AI prediction."
                            )
                        else:
                            st.warning(
                                "Review saved. Incorrect AI prediction."
                            )


# TAB 2 - Ground Truth Visualization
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

        elif not set(mask.getdata()).issubset({0, 255}):

            st.error("Please upload a binary black-and-white mask.")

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


# TAB 3 - Review History
with history:

    st.subheader("Human Review History")

    if FEEDBACK_FILE.exists():

        df = pd.read_csv(
            FEEDBACK_FILE,
            keep_default_na=False
        )

        correct_reviews = (
            df["correct"]
            .astype(str)
            .str.lower()
            .eq("true")
        )

        total = len(df)
        correct_count = int(correct_reviews.sum())
        incorrect_count = total - correct_count

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Reviews", total)
        col2.metric("Correct Predictions", correct_count)
        col3.metric("Incorrect Predictions", incorrect_count)

        st.dataframe(
            df.drop(columns=["image_id"]),
            hide_index=True
        )

        st.download_button(
            label="Download Feedback CSV",
            data=FEEDBACK_FILE.read_bytes(),
            file_name="human_feedback.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No reviews recorded yet. "
            "Analyze an image and submit a human review."
        )

 
with tab4:

    st.header("Model Comparison")

    st.caption(
        "Evaluation of three anomaly detection models "
        "on the MVTec AD Bottle dataset."
    )

    results_dir = Path("outputs")
    comparison_file = results_dir / "model_comparison.csv"

    if comparison_file.exists():

        comparison = pd.read_csv(comparison_file)

        best_model = comparison.loc[
            comparison["pixel_auroc"].idxmax()
        ]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Best Model", best_model["model"])
        col2.metric(
            "Image AUROC",
            f"{best_model['image_auroc']:.2%}"
        )
        col3.metric(
            "Pixel AUROC",
            f"{best_model['pixel_auroc']:.2%}"
        )
        col4.metric("Test Images", 83)

        st.divider()

        st.subheader("Evaluation Results")

        display_results = comparison.copy()

        display_results["image_auroc"] = (
            display_results["image_auroc"]
            .map(lambda value: f"{value:.2%}")
        )

        display_results["pixel_auroc"] = (
            display_results["pixel_auroc"]
            .map(lambda value: f"{value:.2%}")
        )

        display_results.columns = [
            "Model",
            "Image AUROC",
            "Pixel AUROC"
        ]

        st.dataframe(
            display_results,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Evaluation Results",
            data=comparison_file.read_bytes(),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Model Performance")

        comparison_image = results_dir / "model_comparison.png"

        if comparison_image.exists():
            st.image(str(comparison_image))

        st.subheader("ROC Curve Comparison")

        roc_image = results_dir / "all_models_roc.png"

        if roc_image.exists():
            st.image(str(roc_image))

        st.subheader("Training and Validation Loss")

        training_image = results_dir / "training_curves.png"

        if training_image.exists():
            st.image(str(training_image))

        st.caption(
            "PatchCore does not require conventional "
            "epoch-based neural network training."
        )

        st.divider()

        st.subheader("Research Findings")

        st.success(
            f"{best_model['model']} achieved the highest "
            "pixel-level AUROC among the evaluated models "
            "and was selected for the inspection interface."
        )

        st.warning(
            "AUROC is not equivalent to classification accuracy. "
            "The classification threshold was calibrated on held-out normal images. "
            "External industrial validation is still required."
        )

    else:

        st.warning(
            "Evaluation results are not available. "
            "Run the model comparison script first."
        )
       
