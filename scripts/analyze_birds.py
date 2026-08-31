from pathlib import Path

import pandas as pd
import torch
from torch import nn
from sklearn.metrics import confusion_matrix

from src.bird_data import create_bird_dataloaders
from src.bird_model import create_bird_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = 525
MODEL_PATH = Path("models/bird_resnet18_v2_best.pth")

OUTPUT_DIR = Path("bird_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# Device
# --------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# Class names
# --------------------------------------------------

from torchvision.datasets import ImageFolder


test_dataset = ImageFolder(
    "data/test"
)

class_names = {
    index: name
    for index, name in enumerate(
        test_dataset.classes
    )
}

print("Classes found:", len(class_names))

assert len(class_names) == NUM_CLASSES

print(
    "Class 372:",
    class_names[372]
)

print(
    "Class 373:",
    class_names[373]
)

print(
    "Class 374:",
    class_names[374]
)

# --------------------------------------------------
# Data
# --------------------------------------------------

_, _, test_loader = create_bird_dataloaders()

print("Test batches:", len(test_loader))


# --------------------------------------------------
# Model
# --------------------------------------------------

model = create_bird_model(
    num_classes=NUM_CLASSES
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
    )
)

model = model.to(device)
model.eval()


# --------------------------------------------------
# Collect predictions
# --------------------------------------------------

all_labels = []
all_predictions = []

print("\nRunning predictions...")

with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(
        test_loader
    ):

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(
            dim=1
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        if (batch_idx + 1) % 20 == 0:
            print(
                f"  Batch "
                f"{batch_idx + 1}/"
                f"{len(test_loader)}"
            )


# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
)


# --------------------------------------------------
# Per-class statistics
# --------------------------------------------------

rows = []

for class_id in range(NUM_CLASSES):

    total = cm[class_id].sum()

    correct = cm[class_id, class_id]

    accuracy = (
        correct / total
        if total > 0
        else 0
    )

    # Most common incorrect prediction
    row = cm[class_id].copy()

    row[class_id] = 0

    most_common_wrong = row.argmax()

    wrong_count = row[most_common_wrong]

    rows.append(
        {
            "class_id": class_id,
            "species": class_names[class_id],
            "total_images": total,
            "correct": correct,
            "incorrect": total - correct,
            "accuracy": accuracy,
            "accuracy_percent": accuracy * 100,
            "most_common_confusion": class_names[
                most_common_wrong
            ],
            "confusion_count": wrong_count,
        }
    )


results_df = pd.DataFrame(rows)

results_df = results_df.sort_values(
    "accuracy"
)


# --------------------------------------------------
# Save per-class results
# --------------------------------------------------

results_path = (
    OUTPUT_DIR
    / "per_class_accuracy.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)

print(
    f"\nSaved: {results_path}"
)


# --------------------------------------------------
# Worst-performing species
# --------------------------------------------------

print("\n" + "=" * 70)
print("WORST-PERFORMING SPECIES")
print("=" * 70)

print(
    results_df[
        [
            "species",
            "correct",
            "incorrect",
            "accuracy_percent",
            "most_common_confusion",
            "confusion_count",
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# --------------------------------------------------
# Best-performing species
# --------------------------------------------------

print("\n" + "=" * 70)
print("BEST-PERFORMING SPECIES")
print("=" * 70)

print(
    results_df
    .sort_values(
        "accuracy",
        ascending=False,
    )[
        [
            "species",
            "correct",
            "incorrect",
            "accuracy_percent",
        ]
    ]
    .head(25)
    .to_string(index=False)
)


# --------------------------------------------------
# Most common confusion pairs
# --------------------------------------------------

confusions = []

for true_class in range(NUM_CLASSES):

    for predicted_class in range(NUM_CLASSES):

        if true_class == predicted_class:
            continue

        count = cm[
            true_class,
            predicted_class,
        ]

        if count > 0:

            confusions.append(
                {
                    "actual": class_names[
                        true_class
                    ],
                    "predicted": class_names[
                        predicted_class
                    ],
                    "count": count,
                }
            )


confusions_df = pd.DataFrame(
    confusions
)

confusions_df = confusions_df.sort_values(
    "count",
    ascending=False,
)


confusion_path = (
    OUTPUT_DIR
    / "confusion_pairs.csv"
)

confusions_df.to_csv(
    confusion_path,
    index=False,
)

print(
    f"\nSaved: {confusion_path}"
)


# --------------------------------------------------
# Print most common confusions
# --------------------------------------------------

print("\n" + "=" * 70)
print("MOST COMMON CONFUSIONS")
print("=" * 70)

print(
    confusions_df
    .head(30)
    .to_string(index=False)
)


# --------------------------------------------------
# Save raw confusion matrix
# --------------------------------------------------

cm_df = pd.DataFrame(
    cm,
    index=[
        class_names[i]
        for i in range(NUM_CLASSES)
    ],
    columns=[
        class_names[i]
        for i in range(NUM_CLASSES)
    ],
)

cm_path = (
    OUTPUT_DIR
    / "confusion_matrix.csv"
)

cm_df.to_csv(cm_path)

print(
    f"\nSaved: {cm_path}"
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

total = len(all_labels)

correct = sum(
    actual == predicted
    for actual, predicted
    in zip(
        all_labels,
        all_predictions,
    )
)

accuracy = correct / total

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print(f"Test images: {total}")
print(f"Correct:     {correct}")
print(
    f"Accuracy:    {accuracy * 100:.2f}%"
)