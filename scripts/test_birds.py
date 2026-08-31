from pathlib import Path

import torch
from torch import nn

from src.bird_data import create_bird_dataloaders
from src.bird_model import create_bird_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = 525
MODEL_PATH = Path("models/bird_resnet18_v2_best.pth")


# --------------------------------------------------
# Device
# --------------------------------------------------

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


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
        map_location=device
    )
)

model = model.to(device)
model.eval()


# --------------------------------------------------
# Loss
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

total_loss = 0.0

top1_correct = 0
top5_correct = 0

total = 0


with torch.no_grad():

    for batch_idx, (images, labels) in enumerate(
        test_loader
    ):

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        total_loss += (
            loss.item() * images.size(0)
        )

        # Top-1
        predictions = outputs.argmax(
            dim=1
        )

        top1_correct += (
            predictions == labels
        ).sum().item()

        # Top-5
        _, top5_predictions = torch.topk(
            outputs,
            k=5,
            dim=1
        )

        labels_expanded = labels.unsqueeze(1)

        top5_correct += (
            top5_predictions
            == labels_expanded
        ).any(dim=1).sum().item()

        total += labels.size(0)

        if (batch_idx + 1) % 20 == 0:

            print(
                f"  Batch "
                f"{batch_idx + 1}/"
                f"{len(test_loader)}"
            )


# --------------------------------------------------
# Results
# --------------------------------------------------

average_loss = total_loss / total

top1_accuracy = (
    top1_correct / total
)

top5_accuracy = (
    top5_correct / total
)


print("\n" + "=" * 50)
print("Bird Model v2 — Test Results")
print("=" * 50)

print(
    f"Test Loss:       {average_loss:.4f}"
)

print(
    f"Top-1 Accuracy:  "
    f"{top1_accuracy * 100:.2f}%"
)

print(
    f"Top-5 Accuracy:  "
    f"{top5_accuracy * 100:.2f}%"
)

print(
    f"Correct Top-1:   "
    f"{top1_correct}/{total}"
)

print(
    f"Correct Top-5:   "
    f"{top5_correct}/{total}"
)

print("=" * 50)