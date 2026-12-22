"""Create the validated PatchCore-style memory bank using a fixed 167/42 split.

Protocol (MVTec AD bottle):
- Uses only dataset/mvtec-ad/bottle/train/good.
- Splits the 209 normal training images into 167 memory-bank images and
  42 held-out normal validation images (20%, rounded, seed 42).
- Extracts frozen PatchCore features from the 167-image subset only.
- Randomly retains at most 5,000 patch embeddings using seed 42.
- Saves the memory bank and split metadata to
  models/patchcore_memory_bank_validated.pt.

Run from the project root:
    python -m src.train_patchcore_validated

This script builds the memory bank only. Use evaluate_patchcore_validated.py
(or its package-import-corrected version) to calibrate the threshold on the
held-out 42 validation images and evaluate the 83 test images.
"""

from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.patchcore_model import PatchCoreModel

# ------------------------------
# Configuration
# ------------------------------
DATA_ROOT = Path("data/bottle")
TRAIN_ROOT = DATA_ROOT / "train"
MODEL_DIR = Path("models")
MEMORY_PATH = MODEL_DIR / "patchcore_memory_bank_final.pt"

IMAGE_SIZE = 256
BATCH_SIZE = 8
VALIDATION_FRACTION = 0.20
MEMORY_BANK_SIZE = 5000
RANDOM_SEED = 42
FEATURE_DIM = 384

MODEL_DIR.mkdir(parents=True, exist_ok=True)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print("Using device:", DEVICE)

# ------------------------------
# Preprocessing: same as evaluation
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ImageFolder sees only the 'good' class under train/.
dataset = datasets.ImageFolder(root=str(TRAIN_ROOT), transform=transform)
if dataset.classes != ["good"]:
    raise RuntimeError(
        f"Expected only the 'good' class under {TRAIN_ROOT}; found {dataset.classes}"
    )

num_total = len(dataset)
num_validation = max(1, int(round(num_total * VALIDATION_FRACTION)))
num_memory = num_total - num_validation
if num_total != 209 or num_memory != 167 or num_validation != 42:
    raise RuntimeError(
        "Dataset split differs from the validated run: expected 209 total, "
        f"167 memory-bank and 42 validation images; found {num_total}, "
        f"{num_memory}, {num_validation}. Check the dataset version/content."
    )

split_generator = torch.Generator().manual_seed(RANDOM_SEED)
memory_subset, validation_subset = torch.utils.data.random_split(
    dataset,
    [num_memory, num_validation],
    generator=split_generator,
)

# Save the validation indices so the held-out split can be reproduced.
# Indices refer to the ImageFolder ordering of train/good.
memory_indices = list(memory_subset.indices)
validation_indices = list(validation_subset.indices)

memory_loader = DataLoader(
    memory_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# ------------------------------
# Frozen feature extractor
# ------------------------------
model = PatchCoreModel().to(DEVICE)
model.eval()
feature_batches = []

with torch.no_grad():
    for batch_number, (images, _) in enumerate(memory_loader, start=1):
        feature_map = model(images.to(DEVICE))
        patch_features = feature_map.permute(0, 2, 3, 1).reshape(-1, FEATURE_DIM)
        feature_batches.append(patch_features.cpu())
        print(f"Feature batch {batch_number}: {tuple(patch_features.shape)}")

if not feature_batches:
    raise RuntimeError("No memory-bank features were extracted.")

all_features = torch.cat(feature_batches, dim=0)
print("All extracted patch features:", tuple(all_features.shape))

# Match the validated evaluation script's random patch-subset procedure.
if len(all_features) > MEMORY_BANK_SIZE:
    selection_generator = torch.Generator().manual_seed(RANDOM_SEED)
    selected_indices = torch.randperm(
        len(all_features), generator=selection_generator
    )[:MEMORY_BANK_SIZE]
    memory_bank = all_features[selected_indices]
else:
    memory_bank = all_features

payload = {
    "memory_bank": memory_bank.float().cpu(),
    "image_size": IMAGE_SIZE,
    "feature_dim": FEATURE_DIM,
    "memory_training_images": num_memory,
    "validation_images": num_validation,
    "random_seed": RANDOM_SEED,
    "selection_method": "random patch subset",
    "memory_image_indices": memory_indices,
    "validation_image_indices": validation_indices,
}
torch.save(payload, MEMORY_PATH)

print("\nValidated PatchCore-style memory bank created.")
print("Total normal training images:", num_total)
print("Memory-bank images:", num_memory)
print("Held-out validation images:", num_validation)
print("Memory-bank patches:", len(memory_bank))
print("Saved to:", MEMORY_PATH)
print("Note: patch selection is random subset selection, not greedy coreset selection.")
