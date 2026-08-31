import pandas as pd

df = pd.read_csv("data/birds.csv")

class_ids = sorted(df["class id"].unique())

print("Number of unique class IDs:", len(class_ids))

print("Minimum:", min(class_ids))
print("Maximum:", max(class_ids))

expected = set(range(525))
actual = set(class_ids)

missing = sorted(expected - actual)

print("\nMissing class IDs:")
print(missing)

print("\nLast 20 class IDs:")
print(class_ids[-20:])

if missing:
    for class_id in missing:
        print(
            f"\nRows for missing class {class_id}:"
        )
        print(
            df[df["class id"] == class_id]
        )