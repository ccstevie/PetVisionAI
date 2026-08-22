import numpy as np
import onnxruntime as ort
from PIL import Image


MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32,
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32,
)


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.resize(
        (224, 224),
        Image.Resampling.BILINEAR,
    )

    image = np.asarray(image).astype(np.float32) / 255.0

    image = (image - MEAN) / STD

    image = np.transpose(
        image,
        (2, 0, 1),
    )

    image = np.expand_dims(
        image,
        axis=0,
    )

    return image.astype(np.float32)


def predict_topk_onnx(
    image: Image.Image,
    session: ort.InferenceSession,
    class_names: list[str],
    k: int = 5,
):
    image = preprocess_image(image)

    input_name = session.get_inputs()[0].name

    output = session.run(
        None,
        {
            input_name: image,
        },
    )[0]

    probabilities = np.exp(
        output - np.max(
            output,
            axis=1,
            keepdims=True,
        )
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