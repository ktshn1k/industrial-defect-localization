
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from src.inference import load_patchcore, detect_defects


# Project paths
ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "data" / "bottle" / "test"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load model once
print("Loading PatchCore model...")

model, memory_bank, transform, device = load_patchcore()

# Store evaluation results
results = []

# Find all test images
image_paths = sorted(TEST_DIR.rglob("*.png"))

# Analyze each image
for image_path in tqdm(image_paths):

    category = image_path.parent.name

    # Ground truth label
    actual_label = 0 if category == "good" else 1

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    # Model prediction
    original, heatmap, overlay, score = detect_defects(
        image,
        model,
        memory_bank,
        transform,
        device
    )

    results.append({
        "filename": image_path.name,
        "category": category,
        "actual_label": actual_label,
        "anomaly_score": score
    })

# Convert results to a table
df = pd.DataFrame(results)

# Save results
df.to_csv(
    OUTPUT_DIR / "patchcore_evaluation.csv",
    index=False
)

# Show statistics for each category
print("\nEvaluation completed!")
print("Total images:", len(df))

print("\nAnomaly Score Statistics:")

print(
    df.groupby("category")["anomaly_score"]
    .agg(["count", "min", "mean", "max"])
)

# Threshold-independent evaluation
auc = roc_auc_score(
    df["actual_label"],
    df["anomaly_score"]
)

print("\nImage AUROC:", round(auc, 4))
print("Results saved to outputs/patchcore_evaluation.csv")
