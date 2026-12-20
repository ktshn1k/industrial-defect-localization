
import csv
from pathlib import Path
from datetime import datetime, timezone


# Local feedback storage
ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_FILE = ROOT / "data" / "feedback" / "human_feedback.csv"


def save_feedback(
    filename,
    image_id,
    anomaly_score,
    threshold,
    actual_condition,
    explanation
):

    FEEDBACK_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # AI prediction
    predicted_label = (
        "Defective"
        if anomaly_score >= threshold
        else "Good"
    )

    # Human label
    actual_label = (
        "Good"
        if actual_condition == "Good"
        else "Defective"
    )

    # Compare AI and human decisions
    correct = predicted_label == actual_label

    # Create feedback record
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "image_id": image_id,
        "model": "PatchCore",
        "anomaly_score": anomaly_score,
        "threshold": threshold,
        "predicted_label": predicted_label,
        "actual_label": actual_label,
        "actual_condition": actual_condition,
        "correct": correct,
        "explanation": explanation
    }

    # Check whether the CSV already exists
    write_header = (
        not FEEDBACK_FILE.exists()
        or FEEDBACK_FILE.stat().st_size == 0
    )

    with FEEDBACK_FILE.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=record.keys()
        )

        if write_header:
            writer.writeheader()

        writer.writerow(record)

    return record
