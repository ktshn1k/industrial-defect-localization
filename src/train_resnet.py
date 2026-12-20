
import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.resnet_autoencoder import ResNetAutoencoder


# 1. Project settings
DATASET_PATH = "data/bottle/train"
MODEL_PATH = "models"

IMAGE_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.0001

os.makedirs(MODEL_PATH, exist_ok=True)


# 2. Select device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# 3. Image transformations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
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


# 4. Load only defect-free training images
train_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=val_transform
)

# 80% training and 20% validation
total_size = len(train_dataset)
train_size = int(0.8 * total_size)
val_size = total_size - train_size

generator = torch.Generator().manual_seed(42)

train_subset, val_subset = random_split(
    train_dataset,
    [train_size, val_size],
    generator=generator
)

# Give validation its own non-augmented transform
val_subset.dataset = val_dataset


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


# 5. Create ResNet18 Autoencoder
model = ResNetAutoencoder().to(device)

# Freeze pretrained encoder for initial training
for parameter in model.encoder.parameters():
    parameter.requires_grad = False

# Train decoder only
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.decoder.parameters(),
    lr=LEARNING_RATE
)


# 6. Training
history = {
    "train_loss": [],
    "val_loss": []
}

best_val_loss = float("inf")

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for images, _ in train_loader:

        images = images.to(device)

        optimizer.zero_grad()

        reconstructed = model(images)
        loss = criterion(reconstructed, images)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # Validation
    model.eval()
    val_loss = 0.0

    with torch.no_grad():

        for images, _ in val_loader:

            images = images.to(device)

            reconstructed = model(images)
            loss = criterion(reconstructed, images)

            val_loss += loss.item()

    val_loss /= len(val_loader)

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
            os.path.join(MODEL_PATH, "best_resnet_autoencoder.pth")
        )


# 7. Save training history
with open(
    os.path.join(MODEL_PATH, "resnet_training_history.json"),
    "w"
) as file:

    json.dump(history, file, indent=4)


print("\nRESNET18 TRAINING COMPLETED!")
print("Best validation loss:", best_val_loss)
print("Model and training history saved successfully!")
