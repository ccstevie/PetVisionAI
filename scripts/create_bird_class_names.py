from pathlib import Path
import json


TEST_DIR = Path("data/test")
OUTPUT_PATH = Path("data/bird_class_names.json")


# --------------------------------------------------
# Find classes
# --------------------------------------------------

classes = sorted(
    [
        folder.name
        for folder in TEST_DIR.iterdir()
        if folder.is_dir()
    ]
)


print(f"Found {len(classes)} classes")


# --------------------------------------------------
# Verify
# --------------------------------------------------

if len(classes) != 525:
    raise ValueError(
        f"Expected 525 classes, found {len(classes)}"
    )


# --------------------------------------------------
# Build mapping
# --------------------------------------------------

class_names = {
    str(index): name
    for index, name in enumerate(classes)
}


# --------------------------------------------------
# Print important classes
# --------------------------------------------------

print()
print("Class mapping:")
print(f"372: {class_names['372']}")
print(f"373: {class_names['373']}")
print(f"374: {class_names['374']}")


# --------------------------------------------------
# Save
# --------------------------------------------------

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        class_names,
        f,
        indent=2,
        ensure_ascii=False,
    )


print()
print(f"✓ Saved: {OUTPUT_PATH}")