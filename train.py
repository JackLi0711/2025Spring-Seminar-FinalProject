import torch
from ultralytics import YOLO

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_name = 'yolov8s'
model = YOLO(f'models/{model_name}.pt')  # 'ultralytics/cfg/models/v10/yolov10n.yaml'

dataset_name = 'highway_processed'
batch_size = 16
epoch_num = 100

model.train(
    data='./datasets/dataset_highway.yaml',         
    epochs=epoch_num,
    batch=batch_size,
    device=device,
    imgsz=640,
    project=f'results/detect/{dataset_name}/{model_name}',
    name=f'batch{batch_size}_epoch{epoch_num}',
    save_period=10,
    workers=0
)
