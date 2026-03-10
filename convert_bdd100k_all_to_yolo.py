import os
import json
import shutil
from pathlib import Path
from PIL import Image

# === Settings ===
SRC_IMAGE_ROOT = Path("./original_data/bdd100k_images_10k")
SRC_LABEL_ROOT = Path("./original_data/bdd100k_labels_all")
DST_IMAGE_ROOT = Path("./images")
DST_LABEL_ROOT = Path("./labels")
CLASSES = ['car', 'bus', 'truck']
IMG_EXT = ".jpg"

# === Prepare output folders ===
for split in ['train', 'val', 'test']:
    (DST_IMAGE_ROOT / split).mkdir(parents=True, exist_ok=True)
    (DST_LABEL_ROOT / split).mkdir(parents=True, exist_ok=True)

def convert_bbox_xyxy_to_yolo(bbox, img_w, img_h):
    x1, y1, x2, y2 = bbox
    x_center = ((x1 + x2) / 2.0) / img_w
    y_center = ((y1 + y2) / 2.0) / img_h
    width = (x2 - x1) / img_w
    height = (y2 - y1) / img_h
    return [x_center, y_center, width, height]

def process_label(label_file, split):
    with open(label_file, 'r') as f:
        data = json.load(f)

    image_name = data["name"] + IMG_EXT
    src_image_path = SRC_IMAGE_ROOT / split / image_name
    if not src_image_path.exists():
        return False

    img = Image.open(src_image_path)
    img_w, img_h = img.size
    label_lines = []

    for obj in data["frames"][0]["objects"]:
        category = obj.get("category", "")
        if category not in CLASSES:
            continue
        class_id = CLASSES.index(category)
        box = obj.get("box2d", None)
        if box is None:
            continue
        xywh = convert_bbox_xyxy_to_yolo(
            [box["x1"], box["y1"], box["x2"], box["y2"]],
            img_w, img_h
        )
        label_lines.append(f"{class_id} {' '.join(f'{x:.6f}' for x in xywh)}")

    if label_lines:
        shutil.copy(src_image_path, DST_IMAGE_ROOT / split / image_name)
        label_path = DST_LABEL_ROOT / split / f"{data['name']}.txt"
        with open(label_path, "w") as out_f:
            out_f.write("\n".join(label_lines))
        return True
    return False

def main():
    total = 0
    for split in ['val']:
        label_dir = SRC_LABEL_ROOT / split
        for label_file in sorted(label_dir.glob("*.json")):
            if process_label(label_file, split):
                total += 1
    print(f"Done. Converted {total} labeled images.")

if __name__ == "__main__":
    main()
