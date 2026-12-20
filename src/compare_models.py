
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score


OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")

OUTPUT_DIR.mkdir(exist_ok=True)

# Load evaluation results
auto_results = pd.read_csv(
    OUTPUT_DIR / "autoencoder_evaluation.csv"
)

patch_results = pd.read_csv(
    OUTPUT_DIR / "patchcore_evaluation.csv"
)

patch_results["model"] = "PatchCore"

all_results = pd.concat(
    [auto_results, patch_results],
    ignore_index=True
)

# Load model metrics
comparison = pd.read_csv(
    OUTPUT_DIR / "autoencoder_metrics.csv"
)

pixel_text = (
    OUTPUT_DIR / "pixel_evaluation.txt"
).read_text(encoding="utf-8")

patch_pixel_auc = float(
    re.search(
        r"Pixel AUROC:\s*([\d.]+)",
        pixel_text
    ).group(1)
)

patch_metrics = pd.DataFrame([{
    "model": "PatchCore",
    "image_auroc": roc_auc_score(
        patch_results["actual_label"],
        patch_results["anomaly_score"]
    ),
    "pixel_auroc": patch_pixel_auc
}])

comparison = pd.concat(
    [comparison, patch_metrics],
    ignore_index=True
)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Figure 1: Model comparison
fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(comparison))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    comparison["image_auroc"],
    width,
    label="Image AUROC",
    color="#2563eb"
)

bars2 = ax.bar(
    x + width / 2,
    comparison["pixel_auroc"],
    width,
    label="Pixel AUROC",
    color="#16a34a"
)

ax.bar_label(bars1, fmt="%.4f", padding=4)
ax.bar_label(bars2, fmt="%.4f", padding=4)

ax.set_xticks(x, comparison["model"])
ax.set_ylim(0, 1.12)
ax.set_ylabel("AUROC")
ax.set_title("Industrial Defect Detection - Model Comparison")
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5)
ax.legend()
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_comparison.pdf")
plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=300)
plt.close()

# Figure 2: Combined ROC curves
plt.figure(figsize=(8, 7))

for model_name, group in all_results.groupby("model"):

    fpr, tpr, _ = roc_curve(
        group["actual_label"],
        group["anomaly_score"]
    )

    auc = roc_auc_score(
        group["actual_label"],
        group["anomaly_score"]
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc:.4f})"
    )

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "all_models_roc.pdf")
plt.savefig(OUTPUT_DIR / "all_models_roc.png", dpi=300)
plt.close()

# Figure 3: Training and validation loss
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

history_files = [
    ("CNN Autoencoder", "cnn_training_history.json"),
    ("ResNet18 Autoencoder", "resnet_training_history.json")
]

for ax, (name, filename) in zip(axes, history_files):

    history = json.loads(
        (MODEL_DIR / filename).read_text()
    )

    epochs = range(1, len(history["train_loss"]) + 1)

    ax.plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    ax.plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    ax.set_title(name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.pdf")
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=300)
plt.close()

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nAll comparison figures saved successfully!")
