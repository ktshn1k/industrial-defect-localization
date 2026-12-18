
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bottle"

# Load images
good_image = Image.open(DATA_DIR / "train/good/000.png")
defect_image = Image.open(DATA_DIR / "test/broken_large/000.png")
mask_image = Image.open(DATA_DIR / "ground_truth/broken_large/000_mask.png")

# Create visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(good_image)
axes[0].set_title("Defect-free Bottle")

axes[1].imshow(defect_image)
axes[1].set_title("Defective Bottle")

axes[2].imshow(mask_image, cmap="gray")
axes[2].set_title("Ground Truth Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# Save visualization
output_dir = DATA_DIR.parents[1] / "outputs"
output_dir.mkdir(exist_ok=True)

plt.savefig(output_dir / "dataset_preview.png", dpi=300)
plt.show()
