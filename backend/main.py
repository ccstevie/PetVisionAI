from io import BytesIO
import os
import requests

import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.predict import predict_topk_onnx


app = FastAPI(title="PetVisionAI API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://pet-vision-ai-tau.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


MODEL_BASE_URL = (
    "https://huggingface.co/ccstevie/"
    "petvision-resnet18-cat-breeds/resolve/main/"
)

MODEL_DIR = "models"
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "petvision_resnet18_cat_breeds_v1.onnx",
)

MODEL_DATA_PATH = os.path.join(
    MODEL_DIR,
    "petvision_resnet18_cat_breeds_v1.onnx.data",
)


os.makedirs(MODEL_DIR, exist_ok=True)


def download_model_file(url, path):
    if not os.path.exists(path):
        print(f"Downloading {os.path.basename(path)}...")

        response = requests.get(url)
        response.raise_for_status()

        with open(path, "wb") as f:
            f.write(response.content)

        print(f"Downloaded {os.path.basename(path)}.")


download_model_file(
    MODEL_BASE_URL + "petvision_resnet18_cat_breeds_v1.onnx",
    MODEL_PATH,
)

download_model_file(
    MODEL_BASE_URL + "petvision_resnet18_cat_breeds_v1.onnx.data",
    MODEL_DATA_PATH,
)


onnx_session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"],
)


class_names = [
    "abyssinian_cat",
    "american_shorthair_cat",
    "bengal_cat",
    "birman_cat",
    "british_shorthair_cat",
    "cornish_rex_cat",
    "devon_rex_cat",
    "himalayan_cat",
    "maine_coon_cat",
    "manx_cat",
    "norwegian_forest_cat",
    "oriental_shorthair_cat",
    "persian_cat",
    "ragdoll_cat",
    "russian_blue_cat",
    "savannah_cat",
    "scottish_fold_cat",
    "siamese_cat",
    "sphynx_cat",
    "turkish_angora_cat",
]


@app.get("/")
def root():
    return {
        "message": "PetVisionAI API is running!",
        "inference_engine": "ONNX Runtime",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    image = Image.open(
        BytesIO(contents)
    ).convert("RGB")

    results = predict_topk_onnx(
        image,
        onnx_session,
        class_names,
        k=5,
    )

    return {
        "filename": file.filename,
        "predictions": [
            {
                "breed": breed.replace(
                    "_cat", ""
                ).replace(
                    "_", " "
                ).title(),
                "confidence": confidence,
            }
            for breed, confidence in results
        ],
    }