import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO


# Load a model
result_dir = Path("./results/detect")
dataset_name = 'highway_processed'
model_name = 'yolov8n'
setting = 'batch16_epoch100'

model_path = result_dir / dataset_name / model_name / setting / "weights" / "best.pt"
model = YOLO(model_path)
model.eval()

image_dir = Path(f"original_data/label885_out60_roi")  # {dataset_name}/images/test
image_files = sorted(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png")))

# Predict with the model
times = []
for img_path in image_files:
    start = time.time()
    model.predict(
        source=str(img_path),
        conf=0.25,  # Default is 0.25
        iou=0.70,   # Default is 0.70
        save=True,
        save_txt=True,
        save_conf=True,
        project=result_dir / dataset_name / model_name / setting / "predict" / "label885_out60_roi",
        device="cpu",
    )
    times.append(time.time() - start)

if times:
    avg_time = np.mean(times)
    print(f"Average inference time per image: {avg_time:.4f} seconds")
else:
    print("No images found for inference.")