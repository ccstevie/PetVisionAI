import os

import torch
from torch import nn
from torchvision import models


MODEL_PATH = "models/petvision_resnet18_cat_breeds_v1.pth"
OUTPUT_PATH = "models/petvision_resnet18_cat_breeds_v1.onnx"


def main():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 20)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu"
        )
    )

    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)

    os.makedirs("models", exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        OUTPUT_PATH,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {
                0: "batch_size"
            },
            "output": {
                0: "batch_size"
            },
        },
        opset_version=18,
    )

    print(f"Exported model to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()