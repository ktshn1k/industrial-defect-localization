
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from src.inference import load_patchcore, detect_defects


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "bottle"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load model
model, memory_bank, transform, device = load_patchcore()

all_scores = []
all_masks = []

# Evaluate all test images
image_paths = sorted(
    (DATA_DIR / "test").rglob("*.png")
)

for image_path in tqdm(image_paths):

    category = image_path.parent.name

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    # Get the raw anomaly map
    _, _, _, _, anomaly_map = detect_defects(
        image,
        model,
        memory_bank,
        transform,
        device,
        return_raw=True
    )

    height, width = anomaly_map.shape

    # Load the ground truth mask
    if category == "good":

        # Normal bottles have no defective pixels
        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

    else:

        mask_path = (
            DATA_DIR / "ground_truth" / category
            / f"{image_path.stem}_mask.png"
        )

        with Image.open(mask_path) as source:
            mask_image = source.convert("L")

        mask_image = mask_image.resize(
            (width, height),
            Image.Resampling.NEAREST
        )

        mask = (
            np.array(mask_image) > 127
        ).astype(np.uint8)

    # Store every pixel and its ground truth label
    all_scores.append(anomaly_map.flatten())
    all_masks.append(mask.flatten())

# Combine results from all images
scores = np.concatenate(all_scores)
masks = np.concatenate(all_masks)

# Calculate Pixel-level AUROC
pixel_auc = roc_auc_score(masks, scores)

print("\nLocalization evaluation completed!")
print("Images evaluated:", len(image_paths))
print("Pixels evaluated:", len(masks))
print("Pixel AUROC:", round(pixel_auc, 4))

# Save the result
result_file = OUTPUT_DIR / "pixel_evaluation.txt"

result_file.write_text(
    f"Images evaluated: {len(image_paths)}\n"
    f"Pixels evaluated: {len(masks)}\n"
    f"Pixel AUROC: {pixel_auc:.4f}\n",
    encoding="utf-8"
)