
import torch
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms

from .patchcore_model import PatchCoreModel


IMAGE_SIZE = 256
MEMORY_PATH = "models/patchcore_memory_bank_final.pt"


def load_patchcore():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model = PatchCoreModel().to(device)
    model.eval()

    saved_data = torch.load(
        MEMORY_PATH,
        map_location="cpu",
        weights_only=True
    )

    memory_bank = saved_data["memory_bank"].float().to(device)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return model, memory_bank, transform, device


def detect_defects(
    image, model, memory_bank, transform, device,
    return_raw=False
):

    # Convert uploaded image to RGB
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    original = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_tensor = transform(original).unsqueeze(0).to(device)

    # Extract PatchCore features
    with torch.no_grad():
        features = model(image_tensor)

    features = features[0].permute(1, 2, 0).reshape(-1, 384)

    # Calculate nearest-neighbour anomaly distances
    distances = []

    with torch.no_grad():
        for start in range(0, len(features), 256):
            query = features[start:start + 256]
            distance = torch.cdist(query, memory_bank)
            nearest = distance.min(dim=1).values
            distances.append(nearest.cpu())

    distances = torch.cat(distances).numpy()

    # Convert distances into an anomaly heatmap
    anomaly_map = distances.reshape(32, 32)

    anomaly_map = cv2.resize(
        anomaly_map,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # Create coloured heatmap
    heatmap = cv2.normalize(
        anomaly_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    heatmap_colour = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_array = np.array(original)

    overlay = cv2.addWeighted(
        original_array,
        0.6,
        cv2.cvtColor(heatmap_colour, cv2.COLOR_BGR2RGB),
        0.4,
        0
    )

       # Higher score means more anomalous.
    anomaly_score = float(np.mean(
        np.sort(anomaly_map.flatten())[-max(
            1, int(0.01 * anomaly_map.size)
        ):]
    ))

    if return_raw:
        return (
            original_array,
            heatmap,
            overlay,
            anomaly_score,
            anomaly_map
        )

    return original_array, heatmap, overlay, anomaly_score
