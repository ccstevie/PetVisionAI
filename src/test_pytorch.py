import torch

print("PyTorch version:", torch.__version__)

print("\nHardware check:")

if torch.backends.mps.is_available():
    print("✅ MPS available - Apple GPU detected")
else:
    print("❌ MPS not available - using CPU")


device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("\nUsing device:", device)


# Create a tensor on the GPU
x = torch.rand(3, 3).to(device)

print("\nTensor:")
print(x)