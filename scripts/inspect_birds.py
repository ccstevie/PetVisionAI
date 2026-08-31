import pandas as pd
from pathlib import Path


DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "birds.csv"


df = pd.read_csv(CSV_PATH)

validation_counts = (
    df[
        (df["data set"] == "valid")
        & df["filepaths"].apply(
            lambda x: (DATA_DIR / x).exists()
        )
    ]
    .groupby("labels")
    .size()
)

print(validation_counts.describe())

print("\nClasses with zero validation images:")
print(
    validation_counts[
        validation_counts == 0
    ]
)

all_classes = set(df["labels"].unique())
validation_classes = set(validation_counts.index)

missing_validation_classes = sorted(
    all_classes - validation_classes
)

print(
    f"Classes with zero validation images: "
    f"{len(missing_validation_classes)}"
)

print(missing_validation_classes)