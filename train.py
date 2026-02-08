"""
Main Training Script for Phone Usage Detection System
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import config
from src.data_preprocessing import DataPreprocessor
from src.activity_classifier import ActivityClassifier, CustomDataGenerator

class Trainer:
    """Handles model training and evaluation"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.classifier = None
        self.history = None
    
    def prepare_data(self, data_dir: Path):
        """Prepare training data"""
        print("="*60)
        print("DATA PREPARATION")
        print("="*60)
        
        # Load dataset
        train_df = pd.read_csv(config.TRAIN_DIR / 'train.csv')
        val_df = pd.read_csv(config.VAL_DIR / 'val.csv')
        test_df = pd.read_csv(config.TEST_DIR / 'test.csv')
        
        print(f"\nDataset splits:")
        print(f"  Training: {len(train_df)} samples")
        print(f"  Validation: {len(val_df)} samples")
        print(f"  Test: {len(test_df)} samples")
        
        # Display class distribution
        print(f"\nClass distribution (Training):")
        class_counts = train_df['activity'].value_counts()
        for activity, count in class_counts.items():
            print(f"  {activity}: {count} ({count/len(train_df)*100:.1f}%)")
        
        # Create data generators
        train_generator = CustomDataGenerator(
            image_paths=train_df['image_path'].tolist(),
            labels=train_df['label'].tolist(),
            batch_size=config.CLASSIFIER_CONFIG['batch_size'],
            input_size=config.CLASSIFIER_CONFIG['input_size'],
            augment=True,
            shuffle=True
        )
        
        val_generator = CustomDataGenerator(
            image_paths=val_df['image_path'].tolist(),
            labels=val_df['label'].tolist(),
            batch_size=config.CLASSIFIER_CONFIG['batch_size'],
            input_size=config.CLASSIFIER_CONFIG['input_size'],
            augment=False,
            shuffle=False
        )
        
        test_generator = CustomDataGenerator(
            image_paths=test_df['image_path'].tolist(),
            labels=test_df['label'].tolist(),
            batch_size=config.CLASSIFIER_CONFIG['batch_size'],
            input_size=config.CLASSIFIER_CONFIG['input_size'],
            augment=False,
            shuffle=False
        )
        
        return train_generator, val_generator, test_generator
    
    def train_model(self, train_generator, val_generator, 
                   backbone: str = 'mobilenet'):
        """Train the activity classifier"""
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Build model
        self.classifier = ActivityClassifier(backbone=backbone)
        self.classifier.compile_model()
        
        print(f"\nBackbone: {backbone}")
        print(f"Input shape: {config.CLASSIFIER_CONFIG['input_size']}")
        print(f"Number of classes: {config.NUM_CLASSES}")
        print(f"Batch size: {config.CLASSIFIER_CONFIG['batch_size']}")
        print(f"Epochs: {config.CLASSIFIER_CONFIG['epochs']}")
        
        # Get callbacks
        callbacks = self.classifier.get_callbacks(
            str(config.ACTIVITY_CLASSIFIER_PATH)
        )
        
        # Train model (Phase 1: Frozen base)
        print("\n--- Phase 1: Training with frozen base model ---")
        self.history = self.classifier.train(
            train_generator=train_generator,
            val_generator=val_generator,
            epochs=config.CLASSIFIER_CONFIG['epochs'] // 2,
            callbacks=callbacks
        )
        
        # Fine-tune (Phase 2: Unfrozen base)
        print("\n--- Phase 2: Fine-tuning with unfrozen layers ---")
        self.classifier.unfreeze_base_model(num_layers=50)
        
        history_finetune = self.classifier.train(
            train_generator=train_generator,
            val_generator=val_generator,
            epochs=config.CLASSIFIER_CONFIG['epochs'] // 2,
            callbacks=callbacks
        )
        
        # Combine histories
        for key in self.history.history.keys():
            self.history.history[key].extend(history_finetune.history[key])
        
        print("\nTraining completed!")
        
        return self.history
    
    def evaluate_model(self, test_generator):
        """Evaluate model on test set"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Get predictions
        y_pred = []
        y_true = []
        
        for i in range(len(test_generator)):
            X_batch, y_batch = test_generator[i]
            predictions = self.classifier.predict_batch(X_batch)
            
            y_pred.extend(np.argmax(predictions, axis=1))
            y_true.extend(np.argmax(y_batch, axis=1))
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(
            y_true, y_pred,
            target_names=config.ACTIVITY_CLASSES,
            digits=4
        ))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d',
            cmap='Blues',
            xticklabels=config.ACTIVITY_CLASSES,
            yticklabels=config.ACTIVITY_CLASSES
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        cm_path = config.OUTPUTS_DIR / 'confusion_matrix.png'
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        print(f"\nConfusion matrix saved to: {cm_path}")
        
        return y_pred, y_true
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        history_path = config.OUTPUTS_DIR / 'training_history.png'
        plt.savefig(history_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {history_path}")

def main():
    """Main training pipeline"""
    print("="*60)
    print("PHONE USAGE DETECTION - TRAINING PIPELINE")
    print("="*60)
    
    trainer = Trainer()
    
    # Check if data exists
    if not (config.TRAIN_DIR / 'train.csv').exists():
        print("\nERROR: Training data not found!")
        print("Please prepare your dataset first using data_preprocessing.py")
        print("\nExpected files:")
        print(f"  - {config.TRAIN_DIR / 'train.csv'}")
        print(f"  - {config.VAL_DIR / 'val.csv'}")
        print(f"  - {config.TEST_DIR / 'test.csv'}")
        return
    
    try:
        # Prepare data
        train_gen, val_gen, test_gen = trainer.prepare_data(config.DATA_DIR)
        
        # Train model
        history = trainer.train_model(train_gen, val_gen, backbone='mobilenet')
        
        # Plot training history
        trainer.plot_training_history()
        
        # Evaluate model
        y_pred, y_true = trainer.evaluate_model(test_gen)
        
        # Save final model
        trainer.classifier.save_model(str(config.ACTIVITY_CLASSIFIER_PATH))
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nModel saved to: {config.ACTIVITY_CLASSIFIER_PATH}")
        print(f"Results saved to: {config.OUTPUTS_DIR}")
        
    except Exception as e:
        print(f"\nERROR during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
