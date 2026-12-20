
import torch
import torch.nn as nn
from torchvision import models


class ResNetAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Load pretrained ResNet18
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Use ResNet18 as encoder
        self.encoder = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )

        # Decoder: reconstruct the original image
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 3, kernel_size=3, padding=1)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


# Test the model
if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = ResNetAutoencoder().to(device)

    sample = torch.randn(1, 3, 256, 256).to(device)

    output = model(sample)

    print("ResNet18 Autoencoder Test Successful!")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )
