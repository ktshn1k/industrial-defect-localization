
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torchvision import datasets
from torch.utils.data import random_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from src.autoencoder import ConvAutoencoder
from src.resnet_autoencoder import ResNetAutoencoder
from src.evaluate_autoencoders import transform


DATA_DIR = Path("data/bottle")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Reproduce the original training/validation split
dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=transform
)

assert dataset.classes == ["good"]
assert len(dataset) == 209

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

_, validation_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

print("Training images:", train_size)
print("Validation images:", val_size)

# Load previously calculated test scores
test_results = pd.read_csv(
    OUTPUT_DIR / "autoencoder_evaluation.csv"
)

models = [
    (
        "CNN Autoencoder",
        ConvAutoencoder(),
        MODEL_DIR / "best_autoencoder.pth"
    ),
    (
        "ResNet18 Autoencoder",
        ResNetAutoencoder(),
        MODEL_DIR / "best_resnet_autoencoder.pth"
    )
]

metrics = []
validation_records = []

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, (name, model, weights) in zip(axes, models):

    print(f"\nCalibrating {name}...")

    model.load_state_dict(
        torch.load(
            weights,
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    scores = []

    for index in validation_dataset.indices:

        image, _ = dataset[index]

        image = image.unsqueeze(0).to(device)

        with torch.inference_mode():

            reconstructed = model(image)

            anomaly_map = (
                (image - reconstructed)
                .pow(2)
                .mean(dim=1)
                .cpu()
                .numpy()
                .flatten()
            )

        top_count = max(
            1, int(0.01 * anomaly_map.size)
        )

        score = float(
            np.sort(anomaly_map)[-top_count:].mean()
        )

        scores.append(score)

        validation_records.append({
            "model": name,
            "filename": Path(dataset.samples[index][0]).name,
            "anomaly_score": score
        })

    # Calibrate using normal validation images only
    threshold = float(np.percentile(scores, 95))

    # Apply the fixed threshold to the test dataset
    results = test_results[
        test_results["model"] == name
    ].copy()

    assert len(results) == 83

    actual = results["actual_label"].astype(int)

    predicted = (
        results["anomaly_score"] >= threshold
    ).astype(int)

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    metrics.append({
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Good", "Defective"],
        zero_division=0
    )

    print(f"Threshold: {threshold:.6f}")
    print(report)

    report_name = name.lower().replace(" ", "_")

    (OUTPUT_DIR / f"{report_name}_report.txt").write_text(
        f"Validation threshold: {threshold:.6f}\n\n"
        + report,
        encoding="utf-8"
    )

    ConfusionMatrixDisplay.from_predictions(
        actual,
        predicted,
        labels=[0, 1],
        display_labels=["Good", "Defective"],
        cmap="Blues",
        colorbar=False,
        ax=ax
    )

    ax.set_title(name)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "autoencoder_confusion_matrices.pdf"
)

plt.savefig(
    OUTPUT_DIR / "autoencoder_confusion_matrices.png",
    dpi=300
)

plt.close()

pd.DataFrame(validation_records).to_csv(
    OUTPUT_DIR / "autoencoder_validation_scores.csv",
    index=False
)

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUTPUT_DIR / "autoencoder_classification_metrics.csv",
    index=False
)

print("\nCALIBRATED CLASSIFICATION RESULTS")
print(metrics_df.to_string(index=False))

print("\nCalibration completed successfully!")
