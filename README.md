
# Industrial Defect Detection and Localization

## Pattern Recognition – Final Project #8

**Localizing manufacturing defects using only defect-free training images**

### Project Authors

- Vitaliy Danyuk
- Hari Sudheer Nasari


## Overview

This project investigates the use of CNN-based anomaly
detection for automated industrial quality inspection.

The objective is to detect and localize manufacturing
defects in bottle images using only defect-free images
to establish a representation of normal products.

The system combines a PatchCore-based anomaly detection
model with an interactive Streamlit application.

## Features

- Automatic bottle defect detection
- Pixel-level anomaly localization
- Anomaly heatmap visualization
- Anomaly score calculation
- Ground truth mask visualization
- Human-in-the-loop evaluation
- Human review history
- CSV feedback export
- Automated model evaluation
- ROC curves and confusion matrices

## Dataset

The project uses the Bottle category of the MVTec
Anomaly Detection (MVTec AD) dataset.

Official dataset:

https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Bottle dataset mirror:

https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/bottle

| Category | Images |
|---|---:|
| Defect-free training pool | 209 |
| Good test images | 20 |
| Broken large | 20 |
| Broken small | 22 |
| Contamination | 21 |
| Total test images | 83 |
| Ground truth masks | 63 |

The dataset is not included in this repository.
Please obtain it separately and respect the original
dataset license.

## Methodology

The current implementation uses a PatchCore-based
approach with a pretrained ResNet18 backbone.

1. Extract visual features from defect-free images.
2. Store representative normal features in a memory bank.
3. Extract features from a new bottle image.
4. Compare these features with the memory bank.
5. Calculate anomaly scores and anomaly maps.
6. Visualize potentially defective regions.

The pretrained feature extractor is frozen.

Defective test images and ground truth masks are used
for evaluation rather than model fitting.

## Evaluation Results

The current PatchCore implementation was evaluated
on all 83 test images.

| Metric | Result |
|---|---:|
| Image-level AUROC | 1.0000 |
| Pixel-level AUROC | 0.9766 |
| Test images evaluated | 83 |
| Pixels evaluated | 5,439,488 |

Pixel-level evaluation was performed at a resolution
of 256 × 256 pixels.

### Exploratory Classification Results

Using the original experimental threshold of 2.686990:

| Metric | Result |
|---|---:|
| Accuracy | 77.11% |
| Defect Precision | 76.83% |
| Defect Recall | 100% |
| True Positives | 63 |
| True Negatives | 1 |
| False Positives | 19 |
| False Negatives | 0 |

The model achieved complete ranking separation between
normal and defective images on the available test set.
However, the original experimental threshold resulted
in a high false positive rate.

Independent validation-based threshold calibration
is required before reporting final classification
performance or considering industrial deployment.

### Evaluation Figures

- [Confusion Matrix](outputs/patchcore_confusion_matrix.pdf)
- [ROC Curve](outputs/patchcore_roc_curve.pdf)
- [Classification Report](outputs/classification_report.txt)
- [Evaluation Data](outputs/patchcore_evaluation.csv)

## Human-in-the-Loop Evaluation

The Streamlit application allows users to review AI
predictions, specify the actual product condition and
provide explanations for incorrect decisions.

Human feedback is stored locally in CSV format for
further research and error analysis.

The current implementation does not automatically
retrain the model using human feedback.

## Technologies

- Python
- PyTorch
- Torchvision
- ResNet18
- Streamlit
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Project Structure

    industrial-defect-localization/
    ├── .streamlit/
    │   └── config.toml
    ├── data/
    ├── models/
    ├── outputs/
    ├── results/
    ├── src/
    │   ├── patchcore_model.py
    │   ├── inference.py
    │   ├── visualization.py
    │   ├── feedback.py
    │   ├── evaluate_patchcore.py
    │   ├── evaluate_localization.py
    │   ├── analyze_results.py
    │   └── test_inference.py
    ├── app.py
    ├── requirements.txt
    ├── README.md
    └── LICENSE

## Installation

Clone the repository:

    git clone https://github.com/ktshn1k/industrial-defect-localization.git

    cd industrial-defect-localization

Create and activate a Python virtual environment:

    python -m venv .venv

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the dependencies:

    python -m pip install -r requirements.txt

Download the Bottle dataset and place it in:

    data/bottle/

Place the provided PatchCore memory bank in:

    models/patchcore_memory_bank.pt

The memory bank is currently distributed separately.
It is required for inference.

The pretrained ResNet18 weights may be downloaded
automatically on the first run.

## Running the Application

    python -m streamlit run app.py

Open the application in your browser:

http://localhost:8501

## Running Model Evaluation

Image-level evaluation:

    python -m src.evaluate_patchcore

Pixel-level localization evaluation:

    python -m src.evaluate_localization

Classification report and evaluation figures:

    python -m src.analyze_results

## Current Limitations

- Evaluation currently focuses on the Bottle category.
- The classification threshold is exploratory.
- Performance on other industrial products is unknown.
- Different lighting and camera conditions may affect
  anomaly detection performance.
- Human feedback is recorded but not used for automatic
  model retraining.

## Project Status

Phase II technical implementation is in progress.

The additional model comparison, full training
documentation and independent threshold calibration
remain to be completed.

## License

The project's original source code is licensed under
the MIT License.

Third-party datasets, pretrained model weights and
other external resources remain subject to their
respective licenses.
