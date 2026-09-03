# PetVisionAI

PetVisionAI is a deep learning application that uses computer vision to identify cat breeds and bird species from images.

The project combines PyTorch-based model training with ONNX Runtime inference, a FastAPI backend, and a React frontend deployed to the cloud.

## Current Progress

### Machine Learning

- Built image classifiers using ResNet18
- Used transfer learning with ImageNet-pretrained weights
- Implemented stratified train/validation/test splits
- Added image data augmentation
- Fine-tuned ResNet18 models
- Trained a 20-breed cat classifier
- Trained a 525-species bird classifier
- Achieved 72.59% test accuracy on the cat classifier
- Achieved 96.80% test accuracy on the bird classifier
- Achieved 99.66% bird top-5 accuracy
- Evaluated per-class accuracy and confusion patterns
- Exported trained models to ONNX
- Verified PyTorch and ONNX predictions match across the full bird test set
- Added cross-platform device support for CUDA, Apple MPS, and CPU

### Backend

- Built a REST API using FastAPI
- Implemented image upload and prediction endpoints
- Added support for selecting between cat and bird models
- Used ONNX Runtime for production inference
- Hosted trained ONNX models on Hugging Face
- Implemented automatic model downloading when the backend starts
- Added CORS configuration for local and production frontends

### Frontend

- Built a React + TypeScript web application
- Added cat/bird model selection
- Implemented image upload and drag-and-drop functionality
- Added client-side image previews
- Added loading and error states
- Displayed top-5 model predictions and confidence scores

### Deployment

- Deployed the React frontend using Vercel
- Deployed the FastAPI backend using Render
- Hosted ML model artifacts using Hugging Face

## Tech Stack

### Machine Learning

- Python
- PyTorch
- Torchvision
- ResNet18
- Transfer Learning
- CUDA / Apple MPS / CPU

### Model Inference

- ONNX
- ONNX Runtime
- NumPy
- Pillow

### Backend

- FastAPI
- Python
- Uvicorn
- REST API
- CORS

### Frontend

- React
- TypeScript
- Vite
- CSS

### Data Analysis

- Pandas
- NumPy
- Scikit-learn
- Confusion matrices
- Per-class accuracy analysis

### Deployment

- Vercel
- Render
- Hugging Face

## Datasets

### Cat Breed Dataset

PetVisionAI's cat breed classifier uses the
[Cat Breeds Dataset](https://github.com/AtharvaTaras/Cat-Breeds-Dataset).

The dataset contains images across 20 cat breeds and is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Citation:

> Atharva Taras, 2026. Cat Breeds Dataset.

The dataset was built by scraping publicly available images from the web.

Please refer to the original repository for the dataset's licensing and
provenance information.

### Bird Species Dataset

PetVisionAI's bird species uses the 
[Bird Species Dataset](https://www.kaggle.com/datasets/nidafathima21/bird-species-dataset).

The dataset contains 525 bird species.

The model was evaluated on a held-out test set containing 2,625 images.

## Model Performance

### Cat Breed Classifier

- Architecture: ResNet18
- Number of classes: 20
- Test accuracy: 72.59%

### Bird Species Classifier

- Architecture: ResNet18
- Number of classes: 525
- Test images: 2,625
- Top-1 accuracy: 96.80%
- Top-5 accuracy: 99.66%

The bird classifier performs particularly well on clear, representative images similar
to those found in the training dataset. Performance can decrease on real-world images
with different lighting, backgrounds, poses, image quality, or species that are visually
similar.

Per-class accuracy and confusion analysis are generated as part of the model evaluation
pipeline.

## Architecture

```text
                    ┌─────────────────────┐
                    │    React Frontend   │
                    │   TypeScript + Vite │
                    │       Vercel        │
                    └──────────┬──────────┘
                               │
                               │ HTTP POST
                               │ /predict
                               ▼
                    ┌─────────────────────┐
                    │    FastAPI Backend  │
                    │       Render        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    ONNX Runtime     │
                    │                     │
                    │  Cat ResNet18       │
                    │  Bird ResNet18      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Hugging Face Hub   │
                    │                     │
                    │  ONNX model files   │
                    │  Class mappings     │
                    └─────────────────────┘