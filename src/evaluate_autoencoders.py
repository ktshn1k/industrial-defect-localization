
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from src.autoencoder import ConvAutoencoder
from src.resnet_autoencoder import ResNetAutoencoder


DATA_DIR = Path("data/bottle")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 256

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Use the same preprocessing as during training
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def evaluate_model(model, weights_path, model_name):

    print(f"\nEvaluating {model_name}...")

    # Load trained model weights
    model.load_state_dict(
        torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    image_paths = sorted(
        (DATA_DIR / "test").glob("*/*.png")
    )

    if len(image_paths) != 83:
        raise ValueError(
            f"Expected 83 test images, found {len(image_paths)}"
        )

    records = []
    pixel_scores = []
    pixel_labels = []

    for image_path in tqdm(image_paths):

        category = image_path.parent.name
        actual_label = int(category != "good")

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        image_tensor = transform(image).unsqueeze(0).to(device)

        # Reconstruct the image
        with torch.inference_mode():
            reconstructed = model(image_tensor)

            # Calculate pixel-level reconstruction error
            anomaly_map = (
                (image_tensor - reconstructed)
                .pow(2)
                .mean(dim=1)
                .squeeze(0)
                .cpu()
                .numpy()
            )

        # Average the highest 1% of anomaly scores
        flat_scores = anomaly_map.flatten()
        top_count = max(1, int(0.01 * flat_scores.size))

        anomaly_score = float(
            np.sort(flat_scores)[-top_count:].mean()
        )

        # Load the ground truth mask
        if category == "good":

            mask = np.zeros(
                (IMAGE_SIZE, IMAGE_SIZE),
                dtype=np.uint8
            )

        else:

            mask_path = (
                DATA_DIR / "ground_truth" / category
                / f"{image_path.stem}_mask.png"
            )

            with Image.open(mask_path) as source:
                mask_image = source.convert("L").resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    Image.Resampling.NEAREST
                )

            mask = (np.array(mask_image) > 0).astype(np.uint8)

        records.append({
            "model": model_name,
            "filename": image_path.name,
            "category": category,
            "actual_label": actual_label,
            "anomaly_score": anomaly_score
        })

        pixel_scores.append(anomaly_map.flatten())
        pixel_labels.append(mask.flatten())

    results = pd.DataFrame(records)

    image_auc = roc_auc_score(
        results["actual_label"],
        results["anomaly_score"]
    )

    pixel_auc = roc_auc_score(
        np.concatenate(pixel_labels),
        np.concatenate(pixel_scores)
    )

    print(f"\nModel: {model_name}")
    print(f"Images evaluated: {len(results)}")
    print(f"Image AUROC: {image_auc:.4f}")
    print(f"Pixel AUROC: {pixel_auc:.4f}")

    return results, {
        "model": model_name,
        "image_auroc": image_auc,
        "pixel_auroc": pixel_auc
    }


if __name__ == "__main__":

    cnn_results, cnn_metrics = evaluate_model(
        ConvAutoencoder(),
        MODEL_DIR / "best_autoencoder.pth",
        "CNN Autoencoder"
    )

    resnet_results, resnet_metrics = evaluate_model(
        ResNetAutoencoder(),
        MODEL_DIR / "best_resnet_autoencoder.pth",
        "ResNet18 Autoencoder"
    )

    all_results = pd.concat(
        [cnn_results, resnet_results],
        ignore_index=True
    )

    all_results.to_csv(
        OUTPUT_DIR / "autoencoder_evaluation.csv",
        index=False
    )

    comparison = pd.DataFrame([
        cnn_metrics,
        resnet_metrics
    ])

    comparison.to_csv(
        OUTPUT_DIR / "autoencoder_metrics.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nEvaluation completed!")
