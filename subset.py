import os
import shutil
import random
from pathlib import Path

# === TRAIN subset ===
SRC_IMAGE_DIR = Path("images/train")
SRC_LABEL_DIR = Path("labels/train")
DST_IMAGE_DIR = Path("images/train_subset")
DST_LABEL_DIR = Path("labels/train_subset")
NUM_SAMPLES = 1000

DST_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DST_LABEL_DIR.mkdir(parents=True, exist_ok=True)

image_files = list(SRC_IMAGE_DIR.glob("*.jpg"))
image_basenames = [f.stem for f in image_files]
random.shuffle(image_basenames)
subset = image_basenames[:NUM_SAMPLES]
copied = 0

for name in subset:
    img_path = SRC_IMAGE_DIR / f"{name}.jpg"
    label_path = SRC_LABEL_DIR / f"{name}.txt"
    if img_path.exists() and label_path.exists():
        shutil.copy(img_path, DST_IMAGE_DIR / img_path.name)
        shutil.copy(label_path, DST_LABEL_DIR / label_path.name)
        copied += 1
print(f"Copied {copied} image-label pairs to train_subset/")

# === VAL subset ===
SRC_IMAGE_DIR = Path("images/test")
SRC_LABEL_DIR = Path("labels/test")
DST_IMAGE_DIR = Path("images/test_subset")
DST_LABEL_DIR = Path("labels/test_subset")
NUM_SAMPLES = 100

DST_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
DST_LABEL_DIR.mkdir(parents=True, exist_ok=True)

image_files = list(SRC_IMAGE_DIR.glob("*.jpg"))
image_basenames = [f.stem for f in image_files]
random.shuffle(image_basenames)
subset = image_basenames[:NUM_SAMPLES]
copied = 0

for name in subset:
    img_path = SRC_IMAGE_DIR / f"{name}.jpg"
    label_path = SRC_LABEL_DIR / f"{name}.txt"
    if img_path.exists() and label_path.exists():
        shutil.copy(img_path, DST_IMAGE_DIR / img_path.name)
        shutil.copy(label_path, DST_LABEL_DIR / label_path.name)
        copied += 1
print(f"Copied {copied} image-label pairs to val_subset/")

# === dataset.yaml ===
yaml_content = f"""train: images/train_subset
val: images/test_subset
test: images/test_subset

names:
  0: car
  1: bus
  2: truck
"""

with open("dataset_subset.yaml", "w") as f:
    f.write(yaml_content)

print("Generated dataset_subset.yaml")
