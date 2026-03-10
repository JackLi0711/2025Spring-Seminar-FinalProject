# Vehicle Detection Project (YOLO)

This project builds a vehicle detector for three classes (car, bus, truck) using YOLO models, with support for:
- Converting BDD100K annotations into YOLO format
- Building smaller subsets for quick experiments
- Training on processed datasets
- Running batch inference and exporting prediction results

It is organized for a full workflow from data preprocessing to model training and inference.

## 1. Project Purpose
The goal is to train and evaluate lightweight YOLO detectors for traffic scenes, focusing on:
- Efficient experimentation with small/large datasets
- Reproducible training settings
- Easy inference on custom image folders
- Structured output under the results directory for comparison across datasets and model variants

Main target classes:
- car
- bus
- truck

## 2. Python Scripts and Their Functions
- `convert_bdd100k_all_to_yolo.py`  
    Converts BDD100K JSON labels to YOLO TXT labels and copies matched images into YOLO-style split folders.  
    Current behavior:
    - Reads images from `original_data/bdd100k_images_10k`
    - Reads labels from `original_data/bdd100k_labels_all`
    - Writes outputs to images and labels
    - Converts only selected classes: car, bus, truck
    - Processes split list set in the script (currently val only)

- `subset.py`  
    Creates random subsets for faster experiments and writes a small dataset YAML.  
    Current behavior:
    - Samples from `images/train` + `labels/train into train_subset`
    - Samples from `images/test` + `labels/test into test_subset`
    - Generates `dataset_subset.yaml` for subset training/validation/testing

- `train.py`  
    Trains a YOLO model with Ultralytics.  
    Current behavior:
    - Loads selected pretrained model from models
    - Uses dataset config `dataset_highway.yaml`
    - Trains with configured batch size, epochs, image size, workers
    - Saves outputs under `results/detect/dataset_name/model_name`

- `inference.py`  
    Runs inference image-by-image using a trained best.pt checkpoint and records average inference time.  
    Current behavior:
    - Loads checkpoint from `results/detect/.../weights/best.pt`
    - Reads images from `original_data/label885_out60_roi`
    - Saves predicted images and YOLO TXT outputs into a predict folder under results
    - Uses CPU by default in the script

## 3. Workflow Guideline (Preprocessing → Training → Inference)

### Step A: Environment Setup
Install required packages:
- ultralytics
- torch
- pillow
- numpy

Also ensure your model weights exist in models, for example yolov8n.pt or yolov8s.pt.

### Step B: Prepare Data
Option 1: BDD100K conversion
1. Put original images under `original_data/bdd100k_images_10k` with split folders train/val/test.
2. Put original labels under `original_data/bdd100k_labels_all` with split folders train/val/test.
3. Run `convert_bdd100k_all_to_yolo.py`.
4. Converted outputs are generated under images and labels.

Option 2: Use existing processed highway dataset
- Use `dataset_highway.yaml`, which points to `datasets/highway_processed/images and labels`.

Optional: create smaller subsets for quick debugging
1. Run `subset.py`.
2. Use generated subset folders and `dataset_subset.yaml` for fast test runs.

### Step C: Configure Dataset YAML
Choose one dataset config:
- `dataset_bdd100k.yaml` for BDD subset experiments
- `dataset_highway.yaml` for highway_processed training

Check that paths in YAML match your actual directory layout.

### Step D: Train Model
1. Open `train.py`.
2. Set model_name (for example `yolov8s`).
3. Set dataset YAML path in model.train data argument.
4. Set batch size and epoch number.
5. Run training.
6. Trained checkpoints and logs are saved in `results/detect`.

### Step E: Run Inference
1. Open `inference.py`.
2. Set:
    - dataset_name
    - model_name
    - setting (matching your training run folder)
    - image_dir (input images)
3. Run inference.
4. Outputs are saved under `results/detect/.../predict`.
5. Console prints average inference time per image.

## Directory Suggestions
- `./datasets`: dataset YAML files and processed dataset folders
- `./models`: pretrained YOLO model weights
- `./original_data`: raw/source data
- `./results`: training and inference outputs
- `./utils`: notebooks for preprocessing and visualization
