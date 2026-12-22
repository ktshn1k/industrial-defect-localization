
# Industrial Defect Detection and Localization

## Pattern Recognition - Final Project #8

**Localizing manufacturing defects using only defect-free training images**

### University of Europe for Applied Sciences

### Authors

- Vitaliy Danyuk
- Hari Sudheer Nasari

## 1. Project Overview

This project investigates deep learning methods for industrial anomaly detection and defect localization using only defect-free training images.

Three approaches are implemented and compared:

- CNN Autoencoder
- ResNet18 Autoencoder
- PatchCore-style anomaly detection

The best-performing approach is integrated into an interactive Streamlit application for industrial quality inspection and human-in-the-loop evaluation.

## 2. Dataset

The project uses the Bottle category of the MVTec Anomaly Detection (MVTec AD) dataset.

- [Official MVTec AD Dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- [Bottle Dataset Mirror](https://huggingface.co/datasets/foersben/mvtec-ad/tree/main/bottle)

| Dataset subset | Images |
|---|---:|
| Defect-free image pool | 209 |
| Training subset | 167 |
| Validation subset | 42 |
| Good test images | 20 |
| Broken large | 20 |
| Broken small | 22 |
| Contamination | 21 |
| Total test images | 83 |
| Ground truth masks | 63 |

All images are processed at a resolution of 256 x 256 pixels.

The normal image pool is divided into training and validation subsets using random seed 42. Defective test images and their masks are used for evaluation, not model fitting or threshold selection.

The dataset is not included in this repository and must be obtained separately under its original license.

## 3. Methodology

### CNN Autoencoder

A convolutional encoder-decoder architecture learns to reconstruct normal bottle images using Mean Squared Error (MSE) reconstruction loss.

- Training epochs: 20
- Batch size: 16
- Learning rate: 0.001
- Optimizer: Adam

### ResNet18 Autoencoder

A transfer-learning approach uses a pretrained ResNet18 encoder and a convolutional decoder.

- Training epochs: 15
- Batch size: 8
- Learning rate: 0.0001
- Optimizer: Adam

### PatchCore-style Model

The model extracts spatial features from a pretrained ResNet18 backbone and constructs a memory bank representing normal bottle appearances.

- Frozen feature extractor in evaluation mode
- Memory-bank construction from 167 defect-free images
- 5,000 randomly selected patch embeddings
- Feature dimension: 384
- Nearest-neighbor anomaly scoring
- Pixel-level anomaly maps
- Image-level score based on the highest 1% of anomaly scores

The implementation uses random patch-subset selection rather than the greedy coreset selection of the original PatchCore method.

## 4. Threshold Calibration

Thresholds are determined using 42 held-out defect-free validation images.

- Image threshold: 95th percentile of validation image scores
- Pixel threshold: 99th percentile of validation pixel scores

| Threshold | Value |
|---|---:|
| Image-level threshold | 3.425605 |
| Pixel-level threshold | 2.667827 |

Thresholds from the reported experiment are stored in `outputs/patchcore_thresholds.json`.

No test images are used to select these thresholds.

## 5. Experimental Results

All three models were evaluated on the same 83 test images.

| Model | Image AUROC | Pixel AUROC | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| CNN Autoencoder | 70.08% | 55.84% | 66.27% | 92.68% | 60.32% | 73.08% |
| ResNet18 Autoencoder | 93.65% | 63.21% | 87.95% | 93.44% | 90.48% | 91.94% |
| PatchCore | 99.68% | 97.64% | 97.59% | 98.41% | 98.41% | 98.41% |

Accuracy, precision, recall and F1-score refer to image-level binary classification, with defective images treated as the positive class.

PatchCore achieved the highest performance among the evaluated models and was selected for the inspection application.

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

### ROC Curve Comparison

![ROC Curves](outputs/all_models_roc.png)

### Training and Validation Loss

![Training Curves](outputs/training_curves.png)

The autoencoders use epoch-based reconstruction training. PatchCore constructs a feature memory bank and therefore does not produce conventional training-loss curves.

### PatchCore Confusion Matrix

![Confusion Matrix](outputs/patchcore_confusion_matrix.png)

| Classification outcome | Images |
|---|---:|
| True positives | 62 |
| True negatives | 19 |
| False positives | 1 |
| False negatives | 1 |

### Pixel-level Evaluation

| Metric | Result |
|---|---:|
| Pixel AUROC | 97.64% |
| Precision | 49.27% |
| Recall | 88.50% |
| F1-score | 63.30% |
| Evaluated pixels | 5,439,488 |

Pixel-level precision indicates that the model may highlight additional non-defective regions despite its strong anomaly-ranking performance.

## 6. Error Analysis

Two images were incorrectly classified by the final PatchCore model.

| Image | Error | Anomaly score |
|---|---|---:|
| contamination/012.png | False negative | 3.3121 |
| good/006.png | False positive | 3.6771 |

These errors illustrate the limitations of applying a single global classification threshold.

The test-set errors are documented for analysis and are not used to adjust the reported threshold.

## 7. Interactive Application

The Streamlit application provides four main sections:

- AI Inspection
- Ground Truth Visualization
- Review History
- Model Comparison

Application features include anomaly scores, calibrated image classification, heatmaps, defect localization overlays, evaluation charts and CSV feedback export.

Human reviewers can provide the actual product condition and explain incorrect AI predictions.

Human feedback is stored locally for future research. Automatic model retraining from feedback is not implemented.

## 8. Project Structure

    industrial-defect-localization/
    |-- .streamlit/
    |-- data/
    |-- models/
    |-- notebooks/
    |-- outputs/
    |-- src/
    |-- app.py
    |-- CITATION.cff
    |-- requirements.txt
    |-- README.md
    |-- LICENSE

## 9. Installation

Clone the repository:

```bash
git clone https://github.com/ktshn1k/industrial-defect-localization.git
cd industrial-defect-localization
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Obtain the MVTec AD Bottle dataset and arrange it as follows:

    data/bottle/
    |-- train/
    |   |-- good/
    |-- test/
    |   |-- good/
    |   |-- broken_large/
    |   |-- broken_small/
    |   |-- contamination/
    |-- ground_truth/
        |-- broken_large/
        |-- broken_small/
        |-- contamination/

The pretrained ResNet18 weights may be downloaded automatically on the first run.

## 10. Training and Reproducibility

Run the following commands from the repository root to regenerate the model checkpoints:

```bash
python -m src.train_cnn
python -m src.train_resnet
python -m src.train_patchcore_validated
```

Expected checkpoint files:

- `models/best_autoencoder.pth`
- `models/best_resnet_autoencoder.pth`
- `models/patchcore_memory_bank_final.pt`

Trained checkpoint files are excluded from Git. They must be generated using the training scripts or obtained separately.

The reported autoencoder results were calculated using the checkpoints supplied by the project training contributor. Retraining may produce slightly different numerical results.

## 11. Model Evaluation

After generating or obtaining the trained checkpoints, run:

```bash
python -m src.evaluate_autoencoders
python -m src.calibrate_autoencoders
python -m src.evaluate_patchcore
python -m src.evaluate_localization
python -m src.calibrate_patchcore
python -m src.compare_models
```

The evaluation scripts generate CSV metrics, classification reports, confusion matrices and ROC curves in the `outputs` directory.

## 12. Jupyter Notebooks

The notebooks directory contains:

- `CNN_Autoencoder_Training.ipynb`
- `ResNet18_Autoencoder_Training.ipynb`
- `PatchCore_Training.ipynb`

The notebooks document the training methodology and support reproduction of the experiments.

Training is disabled by default to avoid overwriting existing checkpoints. Enable `RUN_TRAINING` to repeat training.

The PatchCore notebook also provides a `RUN_EVALUATION` option.

## 13. Running the Application

Once the model checkpoints and evaluation outputs are available:

```bash
python -m streamlit run app.py
```

Open the application at:

http://localhost:8501

## 14. Limitations

- Evaluation is limited to the Bottle category of MVTec AD.
- Generalization to other products and production environments has not been established.
- Lighting and camera variations may affect anomaly detection.
- Pixel-level precision remains lower than image-level precision.
- The system has not been validated in an operational industrial environment.
- Human feedback does not automatically update model parameters.

## 15. Technologies

Python, PyTorch, Torchvision, Streamlit, OpenCV, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn and Jupyter Notebooks.

## 16. License

The project's original source code is licensed under the MIT License.

External datasets, pretrained weights and other third-party resources are subject to their respective licenses.

## 17. Citation

Please refer to `CITATION.cff` for project citation metadata.
