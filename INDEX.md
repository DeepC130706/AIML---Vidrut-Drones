# 📱 Phone Usage Detection - Project Index

## 🚀 Start Here

### First Time Users
1. Read **QUICKSTART.md** for immediate setup
2. Install dependencies: `pip install -r requirements.txt`
3. Collect data: `python collect_data.py`
4. Train model: `python train.py`
5. Run detection: `python inference.py`

### Documentation
- **README.md** - Complete documentation (comprehensive guide)
- **QUICKSTART.md** - Quick start guide (5-minute setup)
- **PROJECT_SUMMARY.md** - Project overview and statistics

## 📂 File Guide

### Core Scripts (Run These)

| File | Purpose | When to Use |
|------|---------|-------------|
| `collect_data.py` | Data collection | Before training, to gather images |
| `train.py` | Model training | After data collection |
| `inference.py` | Real-time detection | After training, for predictions |
| `utils.py` | Utilities & tools | Anytime for checks/exports |

### Configuration

| File | Purpose |
|------|---------|
| `config.py` | All settings (paths, hyperparameters, classes) |
| `requirements.txt` | Python dependencies |

### Source Code (Internal Modules)

| File | Purpose |
|------|---------|
| `src/phone_detector.py` | YOLOv8 phone detection |
| `src/activity_classifier.py` | Activity classification model |
| `src/data_preprocessing.py` | Data loading & augmentation |

### Notebooks

| File | Purpose |
|------|---------|
| `notebooks/exploration.ipynb` | Data visualization & experimentation |

## 🎯 Common Tasks

### Setup & Installation
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify setup
python utils.py  # Select option 1
```

### Data Collection

**Option 1: Webcam**
```bash
python collect_data.py
# Select option 1
# Follow on-screen instructions
```

**Option 2: From Videos**
```bash
python collect_data.py
# Select option 2
# Enter video path and class
```

**Option 3: Manual Organization**
```
Place images in:
data/raw/
  ├── no_phone/
  ├── calling/
  ├── texting/
  ├── browsing/
  ├── selfie/
  └── holding/
```

### Training

**Basic Training**
```bash
python train.py
```

**Custom Training** (modify config.py first)
```python
# In config.py, adjust:
CLASSIFIER_CONFIG = {
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
}
```

### Inference

**Webcam (Real-time)**
```bash
python inference.py
# Select option 1
# Press 'q' to quit, 's' for screenshot
```

**Video File**
```bash
python inference.py
# Select option 2
# Enter video path
```

**Single Image**
```bash
python inference.py
# Select option 3
# Enter image path
```

### Utilities

```bash
python utils.py

Options:
1. Check setup - Verify installation
2. Dataset info - View dataset statistics
3. Model info - View model details
4. Benchmark - Test inference speed
5. Export model - Convert to ONNX/TFLite
6. Clean outputs - Clear output directory
```

## 📊 Activity Classes

The system detects these 6 activities:

1. **no_phone** - Person not using phone
2. **calling** - Phone held to ear
3. **texting** - Looking down, typing
4. **browsing** - Looking at screen
5. **selfie** - Camera facing user
6. **holding** - Just holding phone

## 🔧 Customization

### Add New Activity Classes

1. Edit `config.py`:
```python
ACTIVITY_CLASSES = [
    "no_phone", "calling", "texting",
    "browsing", "selfie", "holding",
    "gaming",      # Add new class
    "video_call"   # Add new class
]
```

2. Collect data for new classes
3. Retrain model

### Change Model Architecture

Edit `train.py`:
```python
# Options: 'mobilenet', 'resnet', 'efficientnet'
trainer.train_model(train_gen, val_gen, backbone='resnet')
```

### Adjust Detection Thresholds

Edit `config.py`:
```python
YOLO_CONFIG = {
    'conf_threshold': 0.5,  # Lower = more detections
    'iou_threshold': 0.45,
}
```

## 🐛 Troubleshooting

### Problem: "No training data found"
**Solution**: Run data collection first
```bash
python collect_data.py
```

### Problem: CUDA out of memory
**Solution**: Reduce batch size in `config.py`
```python
CLASSIFIER_CONFIG = {
    'batch_size': 16,  # Reduce from 32
}
```

### Problem: Low accuracy
**Solutions**:
1. Collect more diverse data
2. Balance classes equally
3. Increase training epochs
4. Check data quality

### Problem: Slow inference
**Solutions**:
1. Use GPU if available
2. Reduce input resolution
3. Use MobileNet backbone
4. Process in batches

## 📈 Performance Expectations

### With Good Dataset (1000+ images/class)
- Training time: 30-60 minutes (GPU)
- Accuracy: 85-92%
- Real-time FPS: 15-30
- Inference: 30-60ms/frame

### Minimum Dataset Requirements
- Images per class: 500+ (1000+ recommended)
- Image quality: Clear, diverse angles
- Lighting: Various conditions
- Backgrounds: Different environments

## 🎓 Learning Path

### Beginner
1. Run with pre-collected dataset
2. Test on webcam
3. Understand configuration

### Intermediate
1. Collect custom dataset
2. Experiment with hyperparameters
3. Try different backbones
4. Analyze results

### Advanced
1. Modify model architecture
2. Implement new features
3. Optimize for edge devices
4. Create web interface

## 📞 Help & Resources

### Documentation
- README.md - Complete guide
- QUICKSTART.md - Quick setup
- PROJECT_SUMMARY.md - Overview

### Code Examples
- `notebooks/exploration.ipynb` - Interactive examples
- Comments in source files
- Docstrings in functions

### Common Commands
```bash
# Check everything is working
python utils.py  # Option 1

# View dataset stats
python utils.py  # Option 2

# Test inference speed
python utils.py  # Option 4
```

## ✅ Checklist for Success

- [ ] Dependencies installed
- [ ] Data collected (500+ per class)
- [ ] Dataset balanced
- [ ] Model trained
- [ ] Inference tested
- [ ] Performance satisfactory

## 🎉 Next Steps

After basic setup:

1. **Improve Model**
   - Collect more data
   - Try different architectures
   - Fine-tune hyperparameters

2. **Deploy**
   - Create web interface
   - Export to mobile (TFLite)
   - Build API

3. **Extend**
   - Add tracking
   - Implement alerts
   - Create dashboard

## 📧 Support

- Check documentation first
- Review code comments
- Experiment with examples
- Open GitHub issues

---

## Quick Reference Card

### Essential Commands
```bash
# Setup
pip install -r requirements.txt

# Collect Data
python collect_data.py

# Train
python train.py

# Infer
python inference.py

# Utils
python utils.py
```

### Key Files
- config.py - Settings
- train.py - Training
- inference.py - Detection
- utils.py - Tools

### Output Locations
- Models: `models/`
- Results: `outputs/`
- Data: `data/`

---

**Ready to start? Begin with QUICKSTART.md!**
