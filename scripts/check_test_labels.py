from src.bird_data import create_bird_dataloaders


_, _, test_loader = create_bird_dataloaders()

labels = []

for _, batch_labels in test_loader:
    labels.extend(batch_labels.tolist())

unique_labels = sorted(set(labels))

print("Number of unique labels:", len(unique_labels))

print("Minimum label:", min(unique_labels))
print("Maximum label:", max(unique_labels))

missing = sorted(
    set(range(525)) - set(unique_labels)
)

print("\nMissing labels:")
print(missing)

print("\nImages per label:")

from collections import Counter

counts = Counter(labels)

for label in missing:
    print(
        f"Label {label}: {counts[label]} images"
    )

print("\nLabels around 373:")

for label in range(368, 379):
    print(
        f"{label}: {counts[label]} images"
    )