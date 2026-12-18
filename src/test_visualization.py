from PIL import Image
from src.visualization import create_defect_overlay

image = Image.open("data/bottle/test/broken_large/000.png")

mask = Image.open(
    "data/bottle/ground_truth/broken_large/000_mask.png"
)

result = create_defect_overlay(image, mask)

result.show()