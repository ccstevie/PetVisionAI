import pandas as pd


df = pd.read_csv("data/birds.csv")

labels = sorted(df["class id"].unique())

print("Number of unique labels:", len(labels))

print("Minimum label:", min(labels))
print("Maximum label:", max(labels))

print("\nFirst 20 labels:")
print(labels[:20])

print("\nLast 20 labels:")
print(labels[-20:])

expected = list(range(525))

print("\nLabels are exactly 0-524:")
print(labels == expected)

print("\nLabels outside 0-524:")
print([
    label
    for label in labels
    if label < 0 or label >= 525
])