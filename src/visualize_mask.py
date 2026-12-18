
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bottle"

# Load the defective image and its mask
image = Image.open(
    DATA_DIR / "test/broken_large/000.png"
).convert("RGB")

mask = Image.open(
    DATA_DIR / "ground_truth/broken_large/000_mask.png"
).convert("L")

# Convert images into numerical arrays
image_array = np.array(image)
mask_array = np.array(mask)

# Identify defective pixels
defect_pixels = mask_array > 0

# Create a copy of the original image
overlay = image_array.copy()

# Highlight defective pixels in red
overlay[defect_pixels] = (
    0.5 * image_array[defect_pixels]
    + 0.5 * np.array([255, 0, 0])
).astype(np.uint8)

# Display results
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image_array)
axes[0].set_title("Original Image")

axes[1].imshow(mask_array, cmap="gray")
axes[1].set_title("Ground Truth Mask")

axes[2].imshow(overlay)
axes[2].set_title("Defect Overlay")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# Save the result
output_dir = DATA_DIR.parents[1] / "outputs"
output_dir.mkdir(exist_ok=True)

plt.savefig(output_dir / "defect_overlay.png", dpi=300)
plt.show()
