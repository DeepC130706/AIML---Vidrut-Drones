# Phone Usage Detection using AI/ML

A comprehensive AI/ML system for detecting and classifying phone usage activities in real-time using computer vision and deep learning.

## 🎯 Project Overview

This project combines **YOLOv8** for object detection and a **custom CNN classifier** for activity recognition to identify when and how people are using their phones. The system can detect six different phone usage activities:

1. **No Phone** - Person not using a phone
2. **Calling** - Phone held to ear
3. **Texting** - Looking down, typing on phone
4. **Browsing** - Looking at phone screen
5. **Selfie** - Phone in front, camera facing user
6. **Holding** - Just holding phone

## 🏗️ Architecture

### Two-Stage Detection Pipeline

```
Input Image/Video
       ↓
[YOLOv8 Object Detector]
  - Detects persons
  - Detects phones
  - Associates phones with persons
       ↓
[Person-Phone Pair Extraction]
  - Crops person regions
  - Includes context
       ↓
[Activity Classifier (CNN)]
  - MobileNetV2/ResNet50 backbone
  - Custom classification head
  - Predicts activity class
       ↓
Output: Annotated video with activity labels
```

### Model Components

1. **Phone Detector (YOLOv8)**
   - Pre-trained on COCO dataset
   - Detects persons (class 0) and cell phones (class 67)
   - Real-time capable (~30 FPS)

2. **Activity Classifier (CNN)**
   - Transfer learning from ImageNet
   - Fine-tuned on phone usage dataset
   - Multiple backbone options (MobileNetV2, ResNet50, EfficientNet)

## 📁 Project Structure

```
phone_usage_detection/
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
├── train.py                  # Training pipeline
├── inference.py              # Real-time detection
├── data/                     # Dataset directory
│   ├── raw/                  # Raw data
│   ├── processed/            # Processed data
│   ├── train/                # Training set
│   ├── val/                  # Validation set
│   └── test/                 # Test set
├── src/
│   ├── data_preprocessing.py # Data loading & augmentation
│   ├── phone_detector.py     # YOLOv8 phone detector
│   └── activity_classifier.py # Activity classification model
├── models/                   # Saved models
├── outputs/                  # Results & visualizations
└── notebooks/                # Jupyter notebooks
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Webcam (for real-time detection)

### Installation

1. **Clone the repository**
   ```bash
   cd phone_usage_detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Preparation

#### Option 1: Using Videos

Organize your videos by activity class:

```
data/raw/
├── no_phone/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
├── calling/
│   ├── video1.mp4
│   └── ...
├── texting/
├── browsing/
├── selfie/
└── holding/
```

Then run preprocessing:

```python
from src.data_preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()

# Extract frames from videos
video_paths = ["data/raw/calling/video1.mp4", ...]
labels = [1, 1, ...]  # Class IDs

df = preprocessor.create_dataset_from_videos(
    video_paths=video_paths,
    labels=labels,
    output_dir=Path("data/processed"),
    frames_per_video=30
)

# Split dataset
train_df, val_df, test_df = preprocessor.split_dataset(df)
preprocessor.save_split_datasets(train_df, val_df, test_df)
```

#### Option 2: Using Images

Organize images by activity class:

```
data/raw/
├── no_phone/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── calling/
├── texting/
├── browsing/
├── selfie/
└── holding/
```

#### Public Datasets

You can use or combine these datasets:

1. **MPII Human Pose Dataset** - People in various poses
2. **COCO Dataset** - Contains people and phones
3. **Open Images Dataset** - Search for "person", "mobile phone"
4. **Custom Collection** - Record your own videos/images

### Training

1. **Configure settings** in `config.py`:
   ```python
   CLASSIFIER_CONFIG = {
       'input_size': (224, 224),
       'batch_size': 32,
       'epochs': 50,
       'learning_rate': 0.001,
   }
   ```

2. **Run training**:
   ```bash
   python train.py
   ```

   The training process includes:
   - Phase 1: Training with frozen base model
   - Phase 2: Fine-tuning with unfrozen layers
   - Automatic model checkpointing
   - Training visualization
   - Performance metrics

3. **Monitor training**:
   ```bash
   tensorboard --logdir=logs
   ```

### Inference

#### Real-time Webcam Detection

```bash
python inference.py
# Select option 1
```

#### Process Video File

```bash
python inference.py
# Select option 2
# Enter video path
```

#### Process Single Image

```bash
python inference.py
# Select option 3
# Enter image path
```

#### Programmatic Usage

```python
from inference import PhoneUsageDetector

# Initialize detector
detector = PhoneUsageDetector(
    classifier_path="models/activity_classifier.h5"
)

# Process video
detector.process_video(
    video_path="input_video.mp4",
    output_path="output_video.mp4",
    display=True
)
```

## 🎛️ Configuration

Key configuration options in `config.py`:

```python
# Activity classes
ACTIVITY_CLASSES = [
    "no_phone", "calling", "texting", 
    "browsing", "selfie", "holding"
]

# YOLO settings
YOLO_CONFIG = {
    'conf_threshold': 0.5,
    'iou_threshold': 0.45,
    'img_size': 640,
}

# Classifier settings
CLASSIFIER_CONFIG = {
    'input_size': (224, 224),
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
}

# Data augmentation
AUGMENTATION_CONFIG = {
    'rotation_range': 15,
    'width_shift_range': 0.2,
    'horizontal_flip': True,
}
```

## 📊 Model Performance

### Expected Performance (with good dataset)

| Metric | Value |
|--------|-------|
| Overall Accuracy | 85-92% |
| Real-time FPS | 15-30 |
| Inference Time | 30-60ms per frame |

### Per-Class Performance

Results will vary based on dataset quality and size. Typical confusion occurs between:
- Texting ↔ Browsing
- Selfie ↔ Browsing
- Holding ↔ No Phone

## 🔧 Advanced Usage

### Custom Activity Classes

Add or modify classes in `config.py`:

```python
ACTIVITY_CLASSES = [
    "no_phone",
    "calling",
    "texting",
    "browsing",
    "selfie",
    "holding",
    "gaming",      # New class
    "video_call"   # New class
]
```

### Fine-tuning Hyperparameters

Experiment with different backbones:

```python
# In train.py
trainer.train_model(
    train_generator, 
    val_generator, 
    backbone='resnet'  # Options: 'mobilenet', 'resnet', 'efficientnet'
)
```

### Data Augmentation

Customize augmentation in `src/data_preprocessing.py`:

```python
self.augmentation = A.Compose([
    A.Rotate(limit=20, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(p=0.3),
    A.GaussianBlur(p=0.2),
    # Add more augmentations
])
```

## 🎯 Use Cases

1. **Workplace Safety Monitoring**
   - Detect phone usage in restricted areas
   - Monitor driver distraction
   - Track compliance in no-phone zones

2. **Behavioral Analytics**
   - Study phone usage patterns
   - Analyze user engagement
   - Research digital behavior

3. **Accessibility**
   - Assist visually impaired users
   - Gesture-based control systems
   - Activity recognition for elderly care

4. **Smart Environments**
   - Context-aware applications
   - Automated scene understanding
   - Interactive installations

## 📈 Improving Performance

### 1. Dataset Quality
- Collect diverse samples (different lighting, angles, backgrounds)
- Balance classes (equal samples per activity)
- Include edge cases and challenging scenarios
- Use data augmentation effectively

### 2. Model Architecture
- Try different backbones (EfficientNet, Vision Transformer)
- Experiment with ensemble methods
- Use attention mechanisms
- Implement temporal modeling for video

### 3. Training Strategy
- Use learning rate scheduling
- Apply progressive resizing
- Implement mixup/cutmix augmentation
- Use focal loss for imbalanced data

### 4. Post-processing
- Implement temporal smoothing for videos
- Use tracking to maintain consistent IDs
- Apply non-maximum suppression
- Implement confidence thresholding

## 🐛 Troubleshooting

### Common Issues

1. **Low FPS**
   - Reduce input resolution
   - Use lighter backbone (MobileNet)
   - Enable GPU acceleration
   - Batch process frames

2. **Poor Detection**
   - Adjust YOLO confidence threshold
   - Increase training data
   - Improve data quality
   - Fine-tune model longer

3. **CUDA Out of Memory**
   - Reduce batch size
   - Use gradient accumulation
   - Lower image resolution
   - Use mixed precision training

4. **Misclassifications**
   - Collect more challenging examples
   - Balance dataset
   - Increase model capacity
   - Use better augmentation

## 📚 Resources

### Papers
- YOLOv8: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- MobileNetV2: [Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)
- Transfer Learning: [How transferable are features in deep neural networks?](https://arxiv.org/abs/1411.1792)

### Datasets
- [COCO Dataset](https://cocodataset.org/)
- [Open Images](https://storage.googleapis.com/openimages/web/index.html)
- [MPII Human Pose](http://human-pose.mpi-inf.mpg.de/)

### Tools
- [Roboflow](https://roboflow.com/) - Dataset management
- [LabelImg](https://github.com/heartexlabs/labelImg) - Image annotation
- [CVAT](https://github.com/opencv/cvat) - Video annotation

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Add more activity classes
- [ ] Implement temporal modeling (LSTM/Transformer)
- [ ] Create web interface (Streamlit/Gradio)
- [ ] Add model export (ONNX, TFLite)
- [ ] Implement person tracking
- [ ] Add API endpoints
- [ ] Create Docker container
- [ ] Add unit tests

## 📄 License

This project is for educational purposes. Please ensure you have proper permissions before collecting or using data containing people.

## 🙏 Acknowledgments

- Ultralytics for YOLOv8
- TensorFlow/Keras team
- Open source community

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Happy Detecting! 📱🔍**
