"""
Configuration file for Phone Usage Detection System
"""

import os
from pathlib import Path

# Project Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Data Directories
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

# Model Paths
YOLO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
PHONE_DETECTOR_PATH = MODELS_DIR / "phone_detector.pt"
ACTIVITY_CLASSIFIER_PATH = MODELS_DIR / "activity_classifier.h5"

# Activity Classes
ACTIVITY_CLASSES = [
    "no_phone",           # Person not using phone
    "calling",            # Phone to ear
    "texting",            # Looking down at phone, typing
    "browsing",           # Looking at phone screen
    "selfie",             # Phone in front, camera facing
    "holding"             # Just holding phone
]

NUM_CLASSES = len(ACTIVITY_CLASSES)

# Model Hyperparameters
YOLO_CONFIG = {
    'conf_threshold': 0.5,      # Confidence threshold
    'iou_threshold': 0.45,       # IOU threshold for NMS
    'img_size': 640,             # Input image size
    'device': 'cuda',            # cuda or cpu
}

CLASSIFIER_CONFIG = {
    'input_size': (224, 224),
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
}

# Data Augmentation
AUGMENTATION_CONFIG = {
    'rotation_range': 15,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

# Training Settings
TRAIN_CONFIG = {
    'train_split': 0.7,
    'val_split': 0.15,
    'test_split': 0.15,
    'random_seed': 42,
}

# Real-time Detection
REALTIME_CONFIG = {
    'fps_display': True,
    'save_output': True,
    'output_format': 'mp4',
    'display_boxes': True,
    'display_labels': True,
}

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, RAW_DATA_DIR, 
                  PROCESSED_DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
