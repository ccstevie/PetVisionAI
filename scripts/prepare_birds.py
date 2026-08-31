from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "birds.csv"


df = pd.read_csv(CSV_PATH)


# --------------------------------------------------
# Keep only images that actually exist
# --------------------------------------------------

df["full_path"] = df["filepaths"].apply(
    lambda path: DATA_DIR / path
)

df = df[
    df["full_path"].apply(Path.exists)
].copy()


# --------------------------------------------------
# Separate the original splits
# --------------------------------------------------

train_df = df[
    df["data set"] == "train"
].copy()

test_df = df[
    df["data set"] == "test"
].copy()


# --------------------------------------------------
# Create our own balanced validation split
#
# 10 training images per class → validation
# Remaining 120 → training
# --------------------------------------------------

validation_parts = []
new_train_parts = []


for class_id, group in train_df.groupby(
    "class id",
    sort=True,
):
    group = group.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    validation_parts.append(
        group.iloc[:10]
    )

    new_train_parts.append(
        group.iloc[10:]
    )


valid_df = pd.concat(
    validation_parts,
    ignore_index=True,
)

train_df = pd.concat(
    new_train_parts,
    ignore_index=True,
)


# --------------------------------------------------
# Print dataset summary
# --------------------------------------------------

print("Bird dataset prepared!")
print()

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
    f"Number of classes: {df['class id'].nunique()}"
)

print()

print("Images per class:")

print(
    train_df["class id"]
    .value_counts()
    .describe()
)

print()

print("Validation images per class:")

print(
    valid_df["class id"]
    .value_counts()
    .describe()
)

print()

print("Test images per class:")

print(
    test_df["class id"]
    .value_counts()
    .describe()
)