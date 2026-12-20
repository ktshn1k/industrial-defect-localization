
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights


class PatchCoreModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Load pretrained ResNet18
        backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Keep only feature extraction layers
        self.layer0 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # Freeze pretrained feature extractor
        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, x):

        x = self.layer0(x)

        x = self.layer1(x)
        feature2 = self.layer2(x)
        feature3 = self.layer3(feature2)

        # Resize deeper features
        feature3 = F.interpolate(
            feature3,
            size=feature2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Combine feature maps
        features = torch.cat(
            [feature2, feature3],
            dim=1
        )

        return features


if __name__ == "__main__":

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = PatchCoreModel().to(device)

    sample = torch.randn(
        1, 3, 256, 256
    ).to(device)

    with torch.no_grad():
        output = model(sample)

    print("PatchCore feature extraction successful!")
    print("Input shape:", sample.shape)
    print("Feature shape:", output.shape)
    print("Device:", device)
