from src.bird_data import create_bird_dataloaders

train_loader, valid_loader, test_loader = (
    create_bird_dataloaders()
)

print("Train batches:", len(train_loader))
print("Validation batches:", len(valid_loader))
print("Test batches:", len(test_loader))

images, labels = next(iter(train_loader))

print("\nBatch:")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

print("\nFirst 10 labels:")
print(labels[:10])