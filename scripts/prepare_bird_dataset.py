from pathlib import Path
import random

import pandas as pd


DATA_DIR = Path("data")

TRAIN_SOURCE = DATA_DIR / "train"
TEST_SOURCE = DATA_DIR / "test"

TRAIN_OUTPUT = DATA_DIR / "bird_train.csv"
VALID_OUTPUT = DATA_DIR / "bird_valid.csv"
TEST_OUTPUT = DATA_DIR / "bird_test.csv"

VALID_IMAGES_PER_CLASS = 10
TRAIN_IMAGES_PER_CLASS = 120
TEST_IMAGES_PER_CLASS = 5

SEED = 42


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}


def get_images(folder):
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def prepare_dataset():

    print("Finding bird classes...")

    classes = sorted(
        folder.name
        for folder in TRAIN_SOURCE.iterdir()
        if folder.is_dir()
    )

    print(f"Found {len(classes)} classes")

    assert len(classes) == 525, (
        f"Expected 525 classes, found {len(classes)}"
    )

    # --------------------------------------------------
    # Canonical class mapping
    # --------------------------------------------------

    class_to_idx = {
        class_name: index
        for index, class_name in enumerate(classes)
    }

    print()
    print("Class mapping:")
    print(f"372: {classes[372]}")
    print(f"373: {classes[373]}")
    print(f"374: {classes[374]}")

    assert classes[372] == "OSPREY"
    assert classes[373] == "OSTRICH"
    assert classes[374] == "OVENBIRD"

    # --------------------------------------------------
    # Build metadata
    # --------------------------------------------------

    train_rows = []
    valid_rows = []
    test_rows = []

    for class_name in classes:

        class_id = class_to_idx[class_name]

        train_folder = TRAIN_SOURCE / class_name
        test_folder = TEST_SOURCE / class_name

        train_images = get_images(train_folder)
        test_images = get_images(test_folder)

        if len(train_images) != 130:
            raise ValueError(
                f"{class_name}: expected 130 train images, "
                f"found {len(train_images)}"
            )

        if len(test_images) != 5:
            raise ValueError(
                f"{class_name}: expected 5 test images, "
                f"found {len(test_images)}"
            )

        # Deterministic per-class shuffle
        rng = random.Random(
            SEED + class_id
        )

        shuffled = train_images.copy()
        rng.shuffle(shuffled)

        valid_images = shuffled[
            :VALID_IMAGES_PER_CLASS
        ]

        training_images = shuffled[
            VALID_IMAGES_PER_CLASS:
            VALID_IMAGES_PER_CLASS + TRAIN_IMAGES_PER_CLASS
        ]

        # --------------------------------------------------
        # Training
        # --------------------------------------------------

        for image in training_images:

            train_rows.append({
                "filepath": str(
                    image.relative_to(DATA_DIR)
                ).replace("\\", "/"),
                "class_id": class_id,
                "class_name": class_name,
            })

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        for image in valid_images:

            valid_rows.append({
                "filepath": str(
                    image.relative_to(DATA_DIR)
                ).replace("\\", "/"),
                "class_id": class_id,
                "class_name": class_name,
            })

        # --------------------------------------------------
        # Test
        # --------------------------------------------------

        for image in test_images:

            test_rows.append({
                "filepath": str(
                    image.relative_to(DATA_DIR)
                ).replace("\\", "/"),
                "class_id": class_id,
                "class_name": class_name,
            })

    # --------------------------------------------------
    # Save CSVs
    # --------------------------------------------------

    train_df = pd.DataFrame(train_rows)
    valid_df = pd.DataFrame(valid_rows)
    test_df = pd.DataFrame(test_rows)

    train_df.to_csv(
        TRAIN_OUTPUT,
        index=False,
    )

    valid_df.to_csv(
        VALID_OUTPUT,
        index=False,
    )

    test_df.to_csv(
        TEST_OUTPUT,
        index=False,
    )

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    print()
    print("=" * 60)
    print("Bird dataset prepared!")
    print("=" * 60)

    print(
        f"Training images:   {len(train_df):,}"
    )

    print(
        f"Validation images: {len(valid_df):,}"
    )

    print(
        f"Test images:       {len(test_df):,}"
    )

    print(
        f"Number of classes: {len(classes)}"
    )

    print()
    print("Images per class:")

    print(
        train_df.groupby("class_id").size().describe()
    )

    print()
    print("Validation images per class:")

    print(
        valid_df.groupby("class_id").size().describe()
    )

    print()
    print("Test images per class:")

    print(
        test_df.groupby("class_id").size().describe()
    )

    print()
    print("Files created:")

    print(TRAIN_OUTPUT)
    print(VALID_OUTPUT)
    print(TEST_OUTPUT)

    print("=" * 60)


if __name__ == "__main__":
    prepare_dataset()