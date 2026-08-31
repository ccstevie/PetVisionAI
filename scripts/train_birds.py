from pathlib import Path

import torch
from torch import nn, optim

from src.bird_data import create_bird_dataloaders
from src.bird_model import create_bird_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = 525
BATCH_SIZE = 32

HEAD_EPOCHS = 3
FINE_TUNE_EPOCHS = 7

HEAD_LR = 0.001
FINE_TUNE_LR = 0.0001

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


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

train_loader, valid_loader, test_loader = (
    create_bird_dataloaders(
        batch_size=BATCH_SIZE
    )
)


# --------------------------------------------------
# Model
# --------------------------------------------------

model = create_bird_model(
    num_classes=NUM_CLASSES
)

model = model.to(device)


# --------------------------------------------------
# Loss
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate(model, loader):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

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

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                (predictions == labels)
                .sum()
                .item()
            )

            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# --------------------------------------------------
# Training
# --------------------------------------------------

def train_epoch(
    model,
    loader,
    optimizer,
):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(
        loader
    ):

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item() * images.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            (predictions == labels)
            .sum()
            .item()
        )

        total += labels.size(0)

        if (batch_idx + 1) % 100 == 0:

            print(
                f"  Batch "
                f"{batch_idx + 1}/"
                f"{len(loader)}"
            )

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# --------------------------------------------------
# Stage 1: Train classifier head
# --------------------------------------------------

print("\n" + "=" * 50)
print("Stage 1: Training classifier head")
print("=" * 50)


# Freeze backbone
for param in model.parameters():
    param.requires_grad = False


# Unfreeze final layer
for param in model.fc.parameters():
    param.requires_grad = True


optimizer = optim.Adam(
    model.fc.parameters(),
    lr=HEAD_LR,
)


best_val_accuracy = 0


for epoch in range(HEAD_EPOCHS):

    print(
        f"\nEpoch "
        f"{epoch + 1}/{HEAD_EPOCHS}"
    )

    train_loss, train_accuracy = train_epoch(
        model,
        train_loader,
        optimizer,
    )

    val_loss, val_accuracy = validate(
        model,
        valid_loader,
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy * 100:.2f}%"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_DIR
            / "bird_resnet18_v2_head.pth"
        )

        print("✓ Saved best model")


# --------------------------------------------------
# Stage 2: Fine-tune entire network
# --------------------------------------------------

print("\n" + "=" * 50)
print("Stage 2: Fine-tuning entire network")
print("=" * 50)


# Unfreeze everything
for param in model.parameters():
    param.requires_grad = True


optimizer = optim.Adam(
    model.parameters(),
    lr=FINE_TUNE_LR,
)


for epoch in range(FINE_TUNE_EPOCHS):

    print(
        f"\nEpoch "
        f"{epoch + 1}/{FINE_TUNE_EPOCHS}"
    )

    train_loss, train_accuracy = train_epoch(
        model,
        train_loader,
        optimizer,
    )

    val_loss, val_accuracy = validate(
        model,
        valid_loader,
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_accuracy * 100:.2f}%"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy * 100:.2f}%"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            MODEL_DIR
            / "bird_resnet18_v2_best.pth"
        )

        print("✓ Saved best model")


print("\n" + "=" * 50)
print("Training complete!")
print("=" * 50)

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)