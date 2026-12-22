import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from tqdm import tqdm
from torchvision.datasets import ImageFolder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.inference import (
    load_patchcore,
    detect_defects,
    MEMORY_PATH,
)


DATA_ROOT = Path("data/bottle")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)


def main():

    checkpoint = torch.load(
        MEMORY_PATH,
        map_location="cpu",
        weights_only=True
    )

    dataset = ImageFolder(
        str(DATA_ROOT / "train")
    )

    validation_indices = checkpoint[
        "validation_image_indices"
    ]

    memory_indices = checkpoint[
        "memory_image_indices"
    ]

    assert dataset.classes == ["good"]
    assert len(dataset) == 209

    assert len(memory_indices) == 167
    assert len(validation_indices) == 42

    assert not (
        set(memory_indices)
        & set(validation_indices)
    )

    assert (
        set(memory_indices)
        | set(validation_indices)
    ) == set(range(len(dataset)))

    print("Memory-bank images:", len(memory_indices))
    print("Validation images:", len(validation_indices))

    model, memory_bank, transform, device = (
        load_patchcore()
    )

    validation_scores = []
    validation_pixels = []
    validation_rows = []

    print("\nCalibrating PatchCore...")

    for index in tqdm(validation_indices):

        image_path = Path(dataset.samples[index][0])

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        _, _, _, score, anomaly_map = detect_defects(
            image,
            model,
            memory_bank,
            transform,
            device,
            return_raw=True
        )

        validation_scores.append(float(score))

        validation_pixels.append(
            anomaly_map.flatten()
        )

        validation_rows.append({
            "filename": image_path.name,
            "anomaly_score": float(score)
        })

    image_threshold = float(
        np.percentile(validation_scores, 95)
    )

    pixel_threshold = float(
        np.percentile(
            np.concatenate(validation_pixels),
            99
        )
    )

    print(f"\nImage threshold: {image_threshold:.6f}")
    print(f"Pixel threshold: {pixel_threshold:.6f}")

    pd.DataFrame(validation_rows).to_csv(
        OUTPUT_DIR / "patchcore_validation_scores.csv",
        index=False
    )

    # Evaluate fixed thresholds on the test set.

    test_rows = []
    pixel_labels = []
    pixel_predictions = []

    test_paths = sorted(
        (DATA_ROOT / "test").glob("*/*.png")
    )

    print("\nEvaluating test images...")

    for image_path in tqdm(test_paths):

        category = image_path.parent.name
        actual = int(category != "good")

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        _, _, _, score, anomaly_map = detect_defects(
            image,
            model,
            memory_bank,
            transform,
            device,
            return_raw=True
        )

        predicted = int(score > image_threshold)

        test_rows.append({
            "filename": image_path.name,
            "category": category,
            "actual_label": actual,
            "anomaly_score": float(score),
            "predicted_label": predicted
        })

        height, width = anomaly_map.shape

        if actual == 0:

            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

        else:

            mask_path = (
                DATA_ROOT
                / "ground_truth"
                / category
                / f"{image_path.stem}_mask.png"
            )

            with Image.open(mask_path) as source:

                mask = np.array(
                    source.convert("L").resize(
                        (width, height),
                        Image.Resampling.NEAREST
                    )
                ) > 0

        pixel_labels.append(mask.flatten())

        pixel_predictions.append(
            (anomaly_map > pixel_threshold).flatten()
        )

    df = pd.DataFrame(test_rows)

    assert len(df) == 83
    assert df["actual_label"].sum() == 63

    y_true = df["actual_label"]
    y_pred = df["predicted_label"]

    image_metrics = {
        "model": "PatchCore",
        "threshold": image_threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        )
    }

    pd.DataFrame([image_metrics]).to_csv(
        OUTPUT_DIR / "patchcore_classification_metrics.csv",
        index=False
    )

    df.to_csv(
        OUTPUT_DIR / "patchcore_evaluation.csv",
        index=False
    )

    errors = df[y_true != y_pred]

    errors.to_csv(
        OUTPUT_DIR / "patchcore_errors.csv",
        index=False
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Good", "Defective"],
        zero_division=0
    )

    print("\nImage-level classification report:")
    print(report)

    (OUTPUT_DIR / "classification_report.txt").write_text(
        f"Validation-calibrated threshold: {image_threshold:.6f}\n\n"
        + report,
        encoding="utf-8"
    )

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Good", "Defective"],
        yticklabels=["Good", "Defective"]
    )

    plt.title("PatchCore - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    for extension in ["png", "pdf"]:

        plt.savefig(
            OUTPUT_DIR
            / f"patchcore_confusion_matrix.{extension}",
            dpi=300
        )

    plt.close()

    image_auroc = roc_auc_score(
        y_true,
        df["anomaly_score"]
    )

    fpr, tpr, _ = roc_curve(
        y_true,
        df["anomaly_score"]
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"AUROC = {image_auroc:.4f}"
    )

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("PatchCore - Image-level ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    for extension in ["png", "pdf"]:

        plt.savefig(
            OUTPUT_DIR
            / f"patchcore_roc_curve.{extension}",
            dpi=300
        )

    plt.close()

    pixel_true = np.concatenate(pixel_labels)
    pixel_pred = np.concatenate(pixel_predictions)

    pixel_metrics = {
        "threshold": pixel_threshold,
        "precision": precision_score(
            pixel_true, pixel_pred, zero_division=0
        ),
        "recall": recall_score(
            pixel_true, pixel_pred, zero_division=0
        ),
        "f1_score": f1_score(
            pixel_true, pixel_pred, zero_division=0
        )
    }

    pd.DataFrame([pixel_metrics]).to_csv(
        OUTPUT_DIR / "patchcore_pixel_metrics.csv",
        index=False
    )

    thresholds = {
        "memory_bank": str(MEMORY_PATH),
        "memory_sha256": hashlib.sha256(
            Path(MEMORY_PATH).read_bytes()
        ).hexdigest(),
        "validation_images": len(validation_indices),
        "image_percentile": 95,
        "pixel_percentile": 99,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold
    }

    with open(
        OUTPUT_DIR / "patchcore_thresholds.json",
        "w"
    ) as file:

        json.dump(thresholds, file, indent=4)

    print("\nIMAGE-LEVEL METRICS")
    print(pd.DataFrame([image_metrics]).to_string(index=False))

    print("\nPIXEL-LEVEL METRICS")
    print(pd.DataFrame([pixel_metrics]).to_string(index=False))

    print(f"\nImage AUROC: {image_auroc:.4f}")

    print("\nCalibration completed successfully!")


if __name__ == "__main__":
    main()