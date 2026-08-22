# import torch
# import torch.nn as nn
# from src.evaluate import evaluate_model

# def train_model(
#     model,
#     train_loader,
#     val_loader,
#     optimizer,
#     criterion,
#     device,
#     epochs=5
# ):
#     """
#     Train a classification model.

#     Args:
#         model: Neural network.
#         train_loader: Training DataLoader.
#         val_loader: Validation DataLoader.
#         optimizer: Optimizer.
#         criterion: Loss function.
#         device: CPU, CUDA, or MPS.
#         epochs: Number of training epochs.

#     Returns:
#         Trained model.
#     """
    
#     model.to(device)

#     for epoch in range(epochs):

#         model.train()

#         running_loss = 0.0

#         for images, labels in train_loader:

#             images = images.to(device)
#             labels = labels.to(device)

#             optimizer.zero_grad()

#             outputs = model(images)

#             loss = criterion(outputs, labels)

#             loss.backward()

#             optimizer.step()

#             running_loss += loss.item()

#         average_loss = running_loss / len(train_loader)
        
#         accuracy = evaluate_model(
#             model,
#             val_loader,
#             device
#         )
#         print(
#             f"Epoch {epoch+1}/{epochs} | "
#             f"Loss: {average_loss:.4f} | "
#             f"Accuracy: {accuracy:.2%}"
#         )

#     return model

import torch


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs=5
):
    model.to(device)

    best_accuracy = 0.0
    best_state = None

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

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {average_loss:.4f} | "
            f"Accuracy: {accuracy:.2%}"
        )

        # Save best model
        if accuracy > best_accuracy:

            best_accuracy = accuracy

            best_state = {
                key: value.cpu().clone()
                for key, value in model.state_dict().items()
            }

    # Restore best model
    model.load_state_dict(best_state)

    model.to(device)

    print(f"\nBest validation accuracy: {best_accuracy:.2%}")

    return model