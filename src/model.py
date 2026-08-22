import torch.nn as nn
from torchvision import models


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