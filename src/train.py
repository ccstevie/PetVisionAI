import torch
import torch.nn as nn


def train_model(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    epochs=5
):
    model.to(device)

    for epoch in range(epochs):

        model.train()

        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {average_loss:.4f}"
        )

    return model