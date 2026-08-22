# PetVisionAI

A deep learning project using PyTorch to classify pet images.

## Current Progress

- Built a ResNet18 image classifier
- Used transfer learning
- Trained on Oxford-IIIT Pet Dataset
- Implemented inference pipeline
- Built stratified train/validation/test split
- Added data augmentation
- Fine-tuned ResNet18
- Trained a 20-breed cat classifier
- Achieved 72.59% test accuracy
- Added cross-platform device support (CUDA / MPS / CPU)

## Future Goals

- Build FastAPI prediction API
- Build React web application
- Unknown/mixed-breed detection
- Improve model accuracy
- Deploy PetVisionAI

## Dataset

PetVisionAI's cat breed classifier uses the
[Cat Breeds Dataset](https://github.com/AtharvaTaras/Cat-Breeds-Dataset)

The dataset contains images across 20 cat breeds and is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Citation:

> Atharva Taras, 2026. Cat Breeds Dataset.

The dataset was built by scraping publicly available images from the web.
Please refer to the original repository for the dataset's licensing and
provenance information.