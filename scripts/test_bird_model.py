import torch

from src.bird_data import create_bird_dataloaders
from src.bird_model import create_bird_model


# Device
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


print("Using device:", device)


# Data
train_loader, valid_loader, test_loader = (
    create_bird_dataloaders()
)


# Model
model = create_bird_model(
    num_classes=525
)

model = model.to(device)


# Get one batch
images, labels = next(iter(train_loader))

images = images.to(device)


# Forward pass
with torch.no_grad():
    outputs = model(images)


print("Input shape:", images.shape)
print("Output shape:", outputs.shape)
print("Expected output shape:", (32, 525))