
from pathlib import Path
import json

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.autoencoder import ConvAutoencoder


# --------------------------------
# 1. PROJECT SETTINGS
# --------------------------------

DATASET_PATH = Path("data/bottle/train")
MODEL_PATH = Path("models")

IMAGE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001

MODEL_PATH.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)


# --------------------------------
# 2. SELECT DEVICE
# --------------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# --------------------------------
# 3. IMAGE TRANSFORMATIONS
# --------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------
# 4. LOAD NORMAL IMAGES ONLY
# --------------------------------

dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=None
)

print("Training source images:", len(dataset))

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_subset, val_subset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Use separate dataset transformations
train_subset.dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=train_transform
)

val_subset.dataset = datasets.ImageFolder(
    root=str(DATASET_PATH),
    transform=val_transform
)

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", train_size)
print("Validation images:", val_size)


# --------------------------------
# 5. CREATE CNN MODEL
# --------------------------------

model = ConvAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------
# 6. TRAINING FUNCTION
# --------------------------------

history = {
    "train_loss": [],
    "val_loss": []
}

best_val_loss = float("inf")

print("\nStarting CNN training...\n")

for epoch in range(EPOCHS):

    model.train()
    running_train_loss = 0.0

    for images, _ in train_loader:

        images = images.to(device)

        optimizer.zero_grad()

        reconstructed = model(images)

        loss = criterion(reconstructed, images)

        loss.backward()

        optimizer.step()

        running_train_loss += loss.item() * images.size(0)

    train_loss = running_train_loss / train_size

    # --------------------------------
    # 7. VALIDATION
    # --------------------------------

    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():

        for images, _ in val_loader:

            images = images.to(device)

            reconstructed = model(images)

            loss = criterion(reconstructed, images)

            running_val_loss += loss.item() * images.size(0)

    val_loss = running_val_loss / val_size

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Validation Loss: {val_loss:.6f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            MODEL_PATH / "best_autoencoder.pth"
        )


# --------------------------------
# 8. SAVE TRAINING HISTORY
# --------------------------------

with open(
    MODEL_PATH / "cnn_training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


print("\nCNN TRAINING COMPLETED!")
print("Best validation loss:", best_val_loss)
print("Model saved in:", MODEL_PATH)
print("Training history saved successfully!")
