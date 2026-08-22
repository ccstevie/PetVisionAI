import torch
from torchvision import transforms


transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])


def predict_topk(image, model, dataset, device, k=5):

    model.eval()

    image = transform(image)
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        values, indices = torch.topk(probabilities, k)

    results = []

    for value, index in zip(values[0], indices[0]):
        results.append(
            (
                dataset.classes[index.item()],
                value.item()
            )
        )

    return results