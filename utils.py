"""
Utility Script for Common Tasks
Provides helper functions and tools
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from pathlib import Path
import json
import config

class Utils:
    """Utility functions"""
    
    @staticmethod
    def check_setup():
        """Check if project is properly set up"""
        print("="*60)
        print("SETUP VERIFICATION")
        print("="*60)
        
        checks = {
            "Config file": Path("config.py").exists(),
            "Data directory": config.DATA_DIR.exists(),
            "Models directory": config.MODELS_DIR.exists(),
            "Outputs directory": config.OUTPUTS_DIR.exists(),
            "Training data": (config.TRAIN_DIR / 'train.csv').exists(),
            "Validation data": (config.VAL_DIR / 'val.csv').exists(),
            "Test data": (config.TEST_DIR / 'test.csv').exists(),
            "Trained model": config.ACTIVITY_CLASSIFIER_PATH.exists(),
        }
        
        print("\nStatus:")
        for check, status in checks.items():
            icon = "✓" if status else "✗"
            print(f"  {icon} {check}")
        
        all_good = all(checks.values())
        
        if all_good:
            print("\n✅ Setup complete! Ready to train/infer.")
        else:
            print("\n⚠️  Some components missing. See above.")
            print("\nNext steps:")
            if not checks["Training data"]:
                print("  1. Collect data: python collect_data.py")
                print("  2. Prepare dataset: See README.md")
            if not checks["Trained model"]:
                print("  3. Train model: python train.py")
        
        return all_good
    
    @staticmethod
    def dataset_info():
        """Display dataset information"""
        import pandas as pd
        
        print("="*60)
        print("DATASET INFORMATION")
        print("="*60)
        
        try:
            train_df = pd.read_csv(config.TRAIN_DIR / 'train.csv')
            val_df = pd.read_csv(config.VAL_DIR / 'val.csv')
            test_df = pd.read_csv(config.TEST_DIR / 'test.csv')
            
            print(f"\nDataset sizes:")
            print(f"  Training:   {len(train_df):6d} samples")
            print(f"  Validation: {len(val_df):6d} samples")
            print(f"  Test:       {len(test_df):6d} samples")
            print(f"  Total:      {len(train_df) + len(val_df) + len(test_df):6d} samples")
            
            print(f"\nClass distribution (Training):")
            for activity in config.ACTIVITY_CLASSES:
                count = len(train_df[train_df['activity'] == activity])
                pct = count / len(train_df) * 100
                print(f"  {activity:15s}: {count:5d} ({pct:5.1f}%)")
            
            # Check balance
            counts = train_df['activity'].value_counts()
            imbalance_ratio = counts.max() / counts.min()
            
            print(f"\nDataset balance:")
            if imbalance_ratio < 1.5:
                print("  ✓ Well balanced")
            elif imbalance_ratio < 3:
                print("  ⚠️ Slightly imbalanced (consider augmentation)")
            else:
                print("  ✗ Highly imbalanced (needs balancing)")
            
            print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
            
        except FileNotFoundError:
            print("\n✗ Dataset files not found!")
            print("Run data collection and preparation first.")
    
    @staticmethod
    def model_info():
        """Display model information"""
        print("="*60)
        print("MODEL INFORMATION")
        print("="*60)
        
        if config.ACTIVITY_CLASSIFIER_PATH.exists():
            from src.activity_classifier import ActivityClassifier
            import tensorflow as tf
            
            classifier = ActivityClassifier()
            classifier.load_model(str(config.ACTIVITY_CLASSIFIER_PATH))
            
            print(f"\nModel: Activity Classifier")
            print(f"Architecture: CNN with transfer learning")
            print(f"Input shape: {config.CLASSIFIER_CONFIG['input_size']}")
            print(f"Number of classes: {config.NUM_CLASSES}")
            print(f"Total parameters: {classifier.model.count_params():,}")
            
            # Get model size
            model_size = config.ACTIVITY_CLASSIFIER_PATH.stat().st_size / (1024 * 1024)
            print(f"Model size: {model_size:.2f} MB")
            
            print(f"\nClasses:")
            for i, activity in enumerate(config.ACTIVITY_CLASSES):
                print(f"  {i}. {activity}")
        else:
            print("\n✗ Model not found!")
            print("Train the model first: python train.py")
    
    @staticmethod
    def benchmark_inference():
        """Benchmark inference speed"""
        print("="*60)
        print("INFERENCE BENCHMARK")
        print("="*60)
        
        if not config.ACTIVITY_CLASSIFIER_PATH.exists():
            print("\n✗ Model not found! Train first.")
            return
        
        from src.phone_detector import PhoneDetector
        from src.activity_classifier import ActivityClassifier
        import time
        
        # Initialize models
        print("\nInitializing models...")
        phone_detector = PhoneDetector()
        classifier = ActivityClassifier()
        classifier.load_model(str(config.ACTIVITY_CLASSIFIER_PATH))
        
        # Create test image
        test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Benchmark
        n_iterations = 100
        times = []
        
        print(f"Running {n_iterations} iterations...")
        for i in range(n_iterations):
            start = time.time()
            
            # Detection
            detections = phone_detector.detect(test_img)
            pairs = phone_detector.get_person_phone_pairs(detections)
            crops = phone_detector.extract_person_crops(test_img, pairs)
            
            # Classification
            for crop, _ in crops:
                resized = cv2.resize(crop, config.CLASSIFIER_CONFIG['input_size'])
                normalized = resized.astype(np.float32) / 255.0
                _ = classifier.predict(normalized)
            
            times.append(time.time() - start)
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{n_iterations}", end='\r')
        
        # Statistics
        mean_time = np.mean(times) * 1000
        std_time = np.std(times) * 1000
        fps = 1.0 / np.mean(times)
        
        print(f"\n\nResults:")
        print(f"  Average time: {mean_time:.2f} ± {std_time:.2f} ms")
        print(f"  FPS: {fps:.2f}")
        print(f"  Min time: {min(times)*1000:.2f} ms")
        print(f"  Max time: {max(times)*1000:.2f} ms")
    
    @staticmethod
    def export_model():
        """Export model to different formats"""
        print("="*60)
        print("MODEL EXPORT")
        print("="*60)
        
        if not config.ACTIVITY_CLASSIFIER_PATH.exists():
            print("\n✗ Model not found! Train first.")
            return
        
        from src.activity_classifier import ActivityClassifier
        import tensorflow as tf
        
        classifier = ActivityClassifier()
        classifier.load_model(str(config.ACTIVITY_CLASSIFIER_PATH))
        
        print("\nExport options:")
        print("1. SavedModel format (for TensorFlow Serving)")
        print("2. ONNX format (for cross-platform deployment)")
        print("3. TFLite format (for mobile/edge devices)")
        
        choice = input("\nSelect format (1-3): ").strip()
        
        if choice == '1':
            # SavedModel
            output_path = config.MODELS_DIR / 'saved_model'
            classifier.model.save(output_path)
            print(f"\n✓ Saved to: {output_path}")
        
        elif choice == '2':
            # ONNX
            try:
                import tf2onnx
                
                output_path = config.MODELS_DIR / 'model.onnx'
                spec = (tf.TensorSpec((None, *config.CLASSIFIER_CONFIG['input_size'], 3), tf.float32, name="input"),)
                
                tf2onnx.convert.from_keras(
                    classifier.model,
                    input_signature=spec,
                    output_path=str(output_path)
                )
                print(f"\n✓ Saved to: {output_path}")
            except ImportError:
                print("\n✗ tf2onnx not installed!")
                print("Install: pip install tf2onnx")
        
        elif choice == '3':
            # TFLite
            output_path = config.MODELS_DIR / 'model.tflite'
            
            converter = tf.lite.TFLiteConverter.from_keras_model(classifier.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()
            
            with open(output_path, 'wb') as f:
                f.write(tflite_model)
            
            print(f"\n✓ Saved to: {output_path}")
            
            # Size comparison
            original_size = config.ACTIVITY_CLASSIFIER_PATH.stat().st_size / (1024 * 1024)
            tflite_size = output_path.stat().st_size / (1024 * 1024)
            print(f"\nSize comparison:")
            print(f"  Original: {original_size:.2f} MB")
            print(f"  TFLite: {tflite_size:.2f} MB")
            print(f"  Reduction: {(1 - tflite_size/original_size)*100:.1f}%")
        
        else:
            print("\nInvalid choice!")
    
    @staticmethod
    def clean_outputs():
        """Clean output directory"""
        import shutil
        
        print("="*60)
        print("CLEAN OUTPUTS")
        print("="*60)
        
        if config.OUTPUTS_DIR.exists():
            files = list(config.OUTPUTS_DIR.glob('*'))
            print(f"\nFound {len(files)} files in outputs directory")
            
            confirm = input("Delete all? (yes/no): ").strip().lower()
            
            if confirm == 'yes':
                for file in files:
                    if file.is_file():
                        file.unlink()
                    elif file.is_dir():
                        shutil.rmtree(file)
                
                print(f"✓ Cleaned {len(files)} files")
            else:
                print("Cancelled")
        else:
            print("\nOutputs directory doesn't exist")

def main():
    """Main utility menu"""
    print("="*60)
    print("PHONE USAGE DETECTION - UTILITIES")
    print("="*60)
    
    utils = Utils()
    
    print("\nAvailable utilities:")
    print("1. Check setup")
    print("2. Dataset information")
    print("3. Model information")
    print("4. Benchmark inference")
    print("5. Export model")
    print("6. Clean outputs")
    
    choice = input("\nSelect utility (1-6): ").strip()
    
    print()
    
    if choice == '1':
        utils.check_setup()
    elif choice == '2':
        utils.dataset_info()
    elif choice == '3':
        utils.model_info()
    elif choice == '4':
        utils.benchmark_inference()
    elif choice == '5':
        utils.export_model()
    elif choice == '6':
        utils.clean_outputs()
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
