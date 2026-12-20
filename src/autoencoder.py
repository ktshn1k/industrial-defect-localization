
import torch
import torch.nn as nn


class ConvAutoencoder(nn.Module):

    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # ENCODER: Extract image features
        self.encoder = nn.Sequential(

            nn.Conv2d(3, 32, kernel_size=3,
                      stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3,
                      stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3,
                      stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=3,
                      stride=2, padding=1),
            nn.ReLU()
        )

        # DECODER: Reconstruct the image
        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(256, 128, kernel_size=4,
                               stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, kernel_size=4,
                               stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4,
                               stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=4,
                               stride=2, padding=1)
        )

    def forward(self, x):

        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        return reconstructed


# Test the CNN architecture
if __name__ == "__main__":

    model = ConvAutoencoder()

    sample = torch.randn(1, 3, 256, 256)

    output = model(sample)

    print("CNN model created successfully!")
    print("Input shape:", sample.shape)
    print("Output shape:", output.shape)

    print("\nTotal parameters:",
          sum(p.numel() for p in model.parameters()))
