import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def predict_topk_onnx(
    image: Image.Image,
    session: ort.InferenceSession,
    class_names: list[str],
    k: int = 5,
):
    image = transform(image)

    image = image.unsqueeze(0).numpy()

    input_name = session.get_inputs()[0].name

    output = session.run(
        None,
        {
            input_name: image,
        },
    )[0]

    probabilities = np.exp(
        output - np.max(output, axis=1, keepdims=True)
    )

    probabilities /= probabilities.sum(
        axis=1,
        keepdims=True,
    )

    indices = np.argsort(
        probabilities[0]
    )[::-1][:k]

    results = []

    for index in indices:
        results.append(
            (
                class_names[index],
                float(probabilities[0][index]),
            )
        )

    return results