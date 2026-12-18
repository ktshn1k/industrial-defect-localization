import numpy as np
from PIL import Image


def create_defect_overlay(image, mask, alpha=0.5):
    # Convert image to RGB
    image = image.convert("RGB")

    # Convert mask to grayscale and match image size
    mask = mask.convert("L")
    mask = mask.resize(
        image.size,
        Image.Resampling.NEAREST
    )

    # Convert images to numerical arrays
    image_array = np.array(image, dtype=np.float32)
    mask_array = np.array(mask) > 127

    # Create a copy of the original image
    overlay = image_array.copy()

    # Define red color
    red = np.array([255, 0, 0])

    # Highlight defective pixels
    overlay[mask_array] = (
        (1 - alpha) * image_array[mask_array]
        + alpha * red
    )

    return Image.fromarray(overlay.astype(np.uint8))