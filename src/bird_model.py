import torch
from torch import nn
from torchvision import models


def create_bird_model(
    num_classes,
):
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes,
    )

    return model