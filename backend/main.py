from io import BytesIO
import json
import os
import requests

import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Query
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


# ==================================================
# Configuration
# ==================================================

MODEL_DIR = "models"

os.makedirs(
    MODEL_DIR,
    exist_ok=True,
)


# ==================================================
# Hugging Face URLs
# ==================================================

CAT_MODEL_BASE_URL = (
    "https://huggingface.co/ccstevie/"
    "petvision-resnet18-cat-breeds/resolve/main/"
)

BIRD_MODEL_BASE_URL = (
    "https://huggingface.co/ccstevie/"
    "petvision-resnet18-bird-species/resolve/main/"
)


# ==================================================
# Cat model paths
# ==================================================

CAT_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "petvision_resnet18_cat_breeds_v1.onnx",
)

CAT_MODEL_DATA_PATH = os.path.join(
    MODEL_DIR,
    "petvision_resnet18_cat_breeds_v1.onnx.data",
)


# ==================================================
# Bird model paths
# ==================================================

BIRD_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "bird_resnet18_v2.onnx",
)

BIRD_MODEL_DATA_PATH = os.path.join(
    MODEL_DIR,
    "bird_resnet18_v2.onnx.data",
)

BIRD_CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "bird_class_names.json",
)


# ==================================================
# Download helper
# ==================================================

def download_model_file(url, path):

    if os.path.exists(path):
        return

    print(
        f"Downloading {os.path.basename(path)}..."
    )

    response = requests.get(
        url,
        timeout=120,
    )

    response.raise_for_status()

    with open(path, "wb") as f:
        f.write(response.content)

    print(
        f"Downloaded {os.path.basename(path)}."
    )


# ==================================================
# Download cat model
# ==================================================

download_model_file(
    CAT_MODEL_BASE_URL
    + "petvision_resnet18_cat_breeds_v1.onnx",
    CAT_MODEL_PATH,
)

download_model_file(
    CAT_MODEL_BASE_URL
    + "petvision_resnet18_cat_breeds_v1.onnx.data",
    CAT_MODEL_DATA_PATH,
)


# ==================================================
# Download bird model
# ==================================================

download_model_file(
    BIRD_MODEL_BASE_URL
    + "bird_resnet18_v2.onnx",
    BIRD_MODEL_PATH,
)

download_model_file(
    BIRD_MODEL_BASE_URL
    + "bird_resnet18_v2.onnx.data",
    BIRD_MODEL_DATA_PATH,
)

download_model_file(
    BIRD_MODEL_BASE_URL
    + "bird_class_names.json",
    BIRD_CLASS_NAMES_PATH,
)


# ==================================================
# Load ONNX models
# ==================================================

cat_session = ort.InferenceSession(
    CAT_MODEL_PATH,
    providers=["CPUExecutionProvider"],
)

bird_session = ort.InferenceSession(
    BIRD_MODEL_PATH,
    providers=["CPUExecutionProvider"],
)


# ==================================================
# Cat classes
# ==================================================

cat_class_names = [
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


# ==================================================
# Bird classes
# ==================================================

with open(
    BIRD_CLASS_NAMES_PATH,
    "r",
    encoding="utf-8",
) as f:

    bird_class_mapping = json.load(f)


bird_class_names = [
    bird_class_mapping[str(index)]
    for index in range(525)
]


# ==================================================
# Validate bird classes
# ==================================================

assert len(bird_class_names) == 525

print(
    f"Loaded {len(bird_class_names)} bird classes."
)

print(
    "Bird class 372:",
    bird_class_names[372],
)

print(
    "Bird class 373:",
    bird_class_names[373],
)

print(
    "Bird class 374:",
    bird_class_names[374],
)


# ==================================================
# Routes
# ==================================================

@app.get("/")
def root():

    return {
        "message": "PetVisionAI API is running!",
        "inference_engine": "ONNX Runtime",
        "supported_animals": [
            "cat",
            "bird",
        ],
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    animal: str = Query(
        default="cat",
        pattern="^(cat|bird)$",
    ),
):

    contents = await file.read()

    image = Image.open(
        BytesIO(contents)
    ).convert("RGB")


    # --------------------------------------------------
    # Select model
    # --------------------------------------------------

    if animal == "bird":

        session = bird_session
        class_names = bird_class_names

    else:

        session = cat_session
        class_names = cat_class_names


    # --------------------------------------------------
    # Predict
    # --------------------------------------------------

    results = predict_topk_onnx(
        image,
        session,
        class_names,
        k=5,
    )


    # --------------------------------------------------
    # Format response
    # --------------------------------------------------

    predictions = []

    for species, confidence in results:

        if animal == "cat":

            formatted_name = (
                species
                .replace("_cat", "")
                .replace("_", " ")
                .title()
            )

        else:

            formatted_name = (
                species
                .replace("_", " ")
                .title()
            )


        predictions.append(
            {
                "breed": formatted_name,
                "confidence": confidence,
            }
        )


    return {
        "filename": file.filename,
        "animal": animal,
        "predictions": predictions,
    }