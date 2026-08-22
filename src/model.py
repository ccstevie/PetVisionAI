import torch.nn as nn
from torchvision import models
import torch

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def create_model(num_classes):
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    # Unfreeze the last residual block
    for param in model.layer4.parameters():
        param.requires_grad = True

    return model