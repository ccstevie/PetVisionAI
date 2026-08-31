from pathlib import Path

import torch

from src.bird_model import create_bird_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = 525

MODEL_PATH = Path(
    "models/bird_resnet18_v2_best.pth"
)

OUTPUT_PATH = Path(
    "models/bird_resnet18_v2.onnx"
)


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# Create model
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
# Dummy input
# --------------------------------------------------

dummy_input = torch.randn(
    1,
    3,
    224,
    224,
    device=device,
)


# --------------------------------------------------
# Export
# --------------------------------------------------

print("Exporting bird model to ONNX...")

torch.onnx.export(
    model,
    dummy_input,
    OUTPUT_PATH,
    input_names=["input"],
    output_names=["output"],
    opset_version=18,
    dynamic_axes={
        "input": {
            0: "batch_size",
        },
        "output": {
            0: "batch_size",
        },
    },
)

print()
print("✓ Export complete")
print("Saved:", OUTPUT_PATH)