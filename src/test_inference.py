from PIL import Image
import matplotlib.pyplot as plt

from src.inference import load_patchcore, detect_defects

# Load model
print("Loading PatchCore model...")

model, memory_bank, transform, device = load_patchcore()

print("Device:", device)
print("Memory bank shape:", memory_bank.shape)

# Load test image
image = Image.open(
    "data/bottle/test/broken_large/000.png"
).convert("RGB")

# Detect defects
print("Analyzing image...")

original, heatmap, overlay, score = detect_defects(
    image, model, memory_bank, transform, device
)

print("Anomaly score:", score)

# Display results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(original)
axes[0].set_title("Original Image")

axes[1].imshow(heatmap, cmap="jet")
axes[1].set_title("Anomaly Heatmap")

axes[2].imshow(overlay)
axes[2].set_title("Defect Localization")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()