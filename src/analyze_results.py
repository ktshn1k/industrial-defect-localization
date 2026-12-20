
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_curve,
    roc_auc_score
)


# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

# Load saved results
df = pd.read_csv(
    OUTPUT_DIR / "patchcore_evaluation.csv"
)

# Original exploratory threshold from Hari
threshold = 2.686990

# Convert anomaly scores into predicted labels
df["predicted_label"] = (
    df["anomaly_score"] >= threshold
).astype(int)

y_true = df["actual_label"]
y_pred = df["predicted_label"]

# Calculate evaluation metrics
print("Exploratory threshold:", threshold)
print("Accuracy:", accuracy_score(y_true, y_pred))

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Good", "Defective"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save classification report
(OUTPUT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

# Confusion matrix
cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Good", "Defective"],
    yticklabels=["Good", "Defective"]
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("PatchCore - Exploratory Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "patchcore_confusion_matrix.pdf"
)

plt.show()

# ROC curve
fpr, tpr, _ = roc_curve(
    y_true, df["anomaly_score"]
)

auc = roc_auc_score(
    y_true, df["anomaly_score"]
)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"AUROC = {auc:.4f}")
plt.plot([0, 1], [0, 1], "--", color="gray")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("PatchCore - Image-level ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "patchcore_roc_curve.pdf"
)

plt.show()

# Identify incorrect predictions
errors = df[
    df["actual_label"] != df["predicted_label"]
]

errors.to_csv(
    OUTPUT_DIR / "patchcore_errors.csv",
    index=False
)

print("\nIncorrect predictions:")
print(errors.to_string(index=False))
