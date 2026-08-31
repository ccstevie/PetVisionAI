from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from src.bird_model import create_bird_model
from src.bird_data import create_bird_dataloaders


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_CLASSES = 525

PYTORCH_MODEL_PATH = Path(
    "models/bird_resnet18_v2_best.pth"
)

ONNX_MODEL_PATH = Path(
    "models/bird_resnet18_v2.onnx"
)


# --------------------------------------------------
# Device
# --------------------------------------------------

device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# Load PyTorch model
# --------------------------------------------------

pytorch_model = create_bird_model(
    num_classes=NUM_CLASSES
)

pytorch_model.load_state_dict(
    torch.load(
        PYTORCH_MODEL_PATH,
        map_location=device,
    )
)

pytorch_model.eval()


# --------------------------------------------------
# Load ONNX model
# --------------------------------------------------

onnx_session = ort.InferenceSession(
    str(ONNX_MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

input_name = onnx_session.get_inputs()[0].name

print("ONNX input:", input_name)
print(
    "ONNX input shape:",
    onnx_session.get_inputs()[0].shape,
)


# --------------------------------------------------
# Get test data
# --------------------------------------------------

_, _, test_loader = create_bird_dataloaders(
    batch_size=32,
    num_workers=0,
)


# --------------------------------------------------
# Compare predictions
# --------------------------------------------------

print()
print("=" * 60)
print("Comparing PyTorch vs ONNX")
print("=" * 60)

total = 0
matching = 0
max_difference = 0.0

with torch.no_grad():

    for images, labels in test_loader:

        # PyTorch
        pytorch_output = pytorch_model(
            images
        )

        # ONNX
        onnx_input = (
            images.numpy()
            .astype(np.float32)
        )

        onnx_output = onnx_session.run(
            None,
            {
                input_name: onnx_input,
            },
        )[0]

        # Predictions
        pytorch_predictions = (
            pytorch_output.argmax(dim=1)
            .numpy()
        )

        onnx_predictions = (
            onnx_output.argmax(axis=1)
        )

        # Compare
        matching += np.sum(
            pytorch_predictions
            == onnx_predictions
        )

        total += len(labels)

        # Compare raw output values
        difference = np.max(
            np.abs(
                pytorch_output.numpy()
                - onnx_output
            )
        )

        max_difference = max(
            max_difference,
            difference,
        )


print()
print(
    f"Predictions matching: "
    f"{matching}/{total}"
)

print(
    f"Prediction agreement: "
    f"{matching / total * 100:.4f}%"
)

print(
    f"Maximum raw output difference: "
    f"{max_difference:.8f}"
)

print()

if matching == total:
    print("✓ ALL PREDICTIONS MATCH")
else:
    print("⚠ Some predictions differ")