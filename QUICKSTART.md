# Quick Start Guide - Phone Usage Detection

## 🚀 5-Minute Setup

### Step 1: Install Dependencies (2 minutes)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### Step 2: Prepare Data (varies)

You have three options:

#### Option A: Use Pre-collected Images
```bash
# Organize your images like this:
data/raw/
├── no_phone/
├── calling/
├── texting/
├── browsing/
├── selfie/
└── holding/
```

#### Option B: Collect from Webcam
```bash
python collect_data.py
# Select option 1
# Follow on-screen instructions
```

#### Option C: Use Public Datasets
Download from:
- COCO Dataset: https://cocodataset.org/
- Open Images: https://storage.googleapis.com/openimages/web/index.html

### Step 3: Train Model (30-60 minutes)

```bash
python train.py
```

This will:
- ✓ Load and preprocess data
- ✓ Train activity classifier
- ✓ Fine-tune on your dataset
- ✓ Save best model
- ✓ Generate evaluation metrics

### Step 4: Run Inference

#### Real-time Webcam
```bash
python inference.py
# Select option 1
# Press 'q' to quit, 's' for screenshot
```

#### Process Video
```bash
python inference.py
# Select option 2
# Enter video path
```

#### Process Image
```bash
python inference.py
# Select option 3
# Enter image path
```

## 📊 Expected Results

With a good dataset (1000+ images per class):
- Training time: 30-60 minutes on GPU
- Accuracy: 85-92%
- Real-time FPS: 15-30

## 🔍 Troubleshooting

### Issue: "CUDA out of memory"
**Solution**: Reduce batch size in `config.py`
```python
CLASSIFIER_CONFIG = {
    'batch_size': 16,  # Reduce from 32
}
```

### Issue: "No training data found"
**Solution**: Run data collection first
```bash
python collect_data.py
```

### Issue: Low accuracy
**Solutions**:
1. Collect more diverse data
2. Balance classes
3. Train for more epochs
4. Use data augmentation

### Issue: Slow inference
**Solutions**:
1. Use GPU if available
2. Reduce input resolution
3. Use lighter backbone (MobileNet)

## 💡 Tips for Best Results

1. **Data Quality**
   - Diverse lighting conditions
   - Multiple angles
   - Different backgrounds
   - Various phone models

2. **Data Quantity**
   - Minimum: 500 images per class
   - Recommended: 1000+ images per class
   - More is better!

3. **Balance**
   - Equal samples for each class
   - Use data augmentation if imbalanced

4. **Testing**
   - Test on unseen data
   - Verify in different conditions
   - Monitor edge cases

## 📁 Key Files

- `config.py` - All configuration settings
- `train.py` - Training pipeline
- `inference.py` - Real-time detection
- `collect_data.py` - Data collection tool
- `README.md` - Full documentation

## 🎯 Next Steps

1. **Improve Model**
   - Experiment with different backbones
   - Adjust hyperparameters
   - Add more classes

2. **Deploy**
   - Create web interface
   - Export to ONNX/TFLite
   - Build API endpoint

3. **Extend**
   - Add person tracking
   - Implement temporal modeling
   - Create alerts/notifications

## 📞 Need Help?

- Check `README.md` for detailed docs
- Open an issue on GitHub
- Review notebooks in `notebooks/`

## 🎉 You're Ready!

Start collecting data and building your phone usage detector!
