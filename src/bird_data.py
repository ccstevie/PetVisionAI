from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms

from src.bird_dataset import BirdDataset


DATA_DIR = Path("data")

TRAIN_CSV = DATA_DIR / "bird_train.csv"
VALID_CSV = DATA_DIR / "bird_valid.csv"
TEST_CSV = DATA_DIR / "bird_test.csv"


# --------------------------------------------------
# Transforms
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


valid_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

def create_bird_dataloaders(
    batch_size=32,
    num_workers=0,
):

    train_df = pd.read_csv(TRAIN_CSV)
    valid_df = pd.read_csv(VALID_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # --------------------------------------------------
    # Verify dataset
    # --------------------------------------------------

    assert len(train_df) == 63_000
    assert len(valid_df) == 5_250
    assert len(test_df) == 2_625

    assert train_df["class_id"].nunique() == 525
    assert valid_df["class_id"].nunique() == 525
    assert test_df["class_id"].nunique() == 525

    assert set(train_df["class_id"]) == set(
        valid_df["class_id"]
    )

    assert set(train_df["class_id"]) == set(
        test_df["class_id"]
    )

    # --------------------------------------------------
    # Datasets
    # --------------------------------------------------

    train_dataset = BirdDataset(
        train_df,
        data_dir=DATA_DIR,
        transform=train_transform,
    )

    valid_dataset = BirdDataset(
        valid_df,
        data_dir=DATA_DIR,
        transform=valid_transform,
    )

    test_dataset = BirdDataset(
        test_df,
        data_dir=DATA_DIR,
        transform=valid_transform,
    )

    # --------------------------------------------------
    # DataLoaders
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return (
        train_loader,
        valid_loader,
        test_loader,
    )