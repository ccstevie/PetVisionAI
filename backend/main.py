from io import BytesIO
import os
import requests

import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models
from torch import nn

from src.model import get_device
from src.predict import predict_topk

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

# device = get_device()
# PROD
device = torch.device(os.getenv("DEVICE", "cpu"))

# Load model
MODEL_URL = (
    "https://huggingface.co/ccstevie/"
    "petvision-resnet18-cat-breeds/resolve/main/"
    "petvision_resnet18_cat_breeds_v1.pth"
)

MODEL_PATH = "models/petvision_resnet18_cat_breeds_v1.pth"

os.makedirs("models", exist_ok=True)

if not os.path.exists(MODEL_PATH):
    print("Downloading model from Hugging Face...")

    response = requests.get(MODEL_URL)
    response.raise_for_status()

    with open(MODEL_PATH, "wb") as f:
        f.write(response.content)

    print("Model downloaded.")

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 20)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model = model.to(device)
model.eval()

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
        "device": str(device),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    image = Image.open(BytesIO(contents)).convert("RGB")

    results = predict_topk(
        image,
        model,
        type("Dataset", (), {"classes": class_names})(),
        device,
        k=5,
    )

    return {
        "filename": file.filename,
        "predictions": [
            {
                "breed": breed.replace("_cat", "").replace("_", " ").title(),
                "confidence": confidence,
            }
            for breed, confidence in results
        ],
    }