"""
Data Collection Script
Helps collect training data for phone usage detection
"""

import cv2
import numpy as np
from pathlib import Path
import time
import config

class DataCollector:
    """Interactive data collection tool"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create class directories
        for activity in config.ACTIVITY_CLASSES:
            (self.output_dir / activity).mkdir(exist_ok=True)
        
        self.current_class = 0
        self.frame_count = 0
    
    def collect_from_webcam(self, duration_per_class: int = 60):
        """
        Collect data from webcam
        Args:
            duration_per_class: Seconds to collect per activity class
        """
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("="*60)
        print("DATA COLLECTION MODE")
        print("="*60)
        print("\nInstructions:")
        print("- Perform each activity when prompted")
        print("- Press SPACE to start/stop recording")
        print("- Press 'n' to move to next class")
        print("- Press 'q' to quit")
        print("\nActivity Classes:")
        for i, activity in enumerate(config.ACTIVITY_CLASSES):
            print(f"  {i+1}. {activity}")
        
        recording = False
        current_class = 0
        frames_recorded = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Create display
            display = frame.copy()
            h, w = display.shape[:2]
            
            # Add info overlay
            activity = config.ACTIVITY_CLASSES[current_class]
            status = "RECORDING" if recording else "PAUSED"
            color = (0, 0, 255) if recording else (128, 128, 128)
            
            # Status bar
            cv2.rectangle(display, (0, 0), (w, 80), (0, 0, 0), -1)
            cv2.putText(display, f"Activity: {activity}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(display, f"Status: {status}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(display, f"Frames: {frames_recorded}", (w-200, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Show class list
            y_offset = 100
            for i, act in enumerate(config.ACTIVITY_CLASSES):
                color = (0, 255, 0) if i == current_class else (200, 200, 200)
                cv2.putText(display, f"{i+1}. {act}", (10, y_offset + i*30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
            
            cv2.imshow('Data Collection', display)
            
            # Save frame if recording
            if recording:
                filename = f"{activity}_{int(time.time())}_{frames_recorded:05d}.jpg"
                filepath = self.output_dir / activity / filename
                cv2.imwrite(str(filepath), frame)
                frames_recorded += 1
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                recording = not recording
                if recording:
                    print(f"\n📹 Recording {activity}...")
                else:
                    print(f"⏸  Paused. Recorded {frames_recorded} frames for {activity}")
            elif key == ord('n'):
                if current_class < len(config.ACTIVITY_CLASSES) - 1:
                    current_class += 1
                    frames_recorded = 0
                    recording = False
                    print(f"\n➡️  Moved to: {config.ACTIVITY_CLASSES[current_class]}")
                else:
                    print("\n✅ All classes completed!")
            elif ord('1') <= key <= ord('6'):
                current_class = key - ord('1')
                frames_recorded = 0
                recording = False
                print(f"\n🔄 Switched to: {config.ACTIVITY_CLASSES[current_class]}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("DATA COLLECTION COMPLETED")
        print("="*60)
        self.print_statistics()
    
    def collect_from_video(self, video_path: str, activity_class: str):
        """
        Extract frames from a video file
        Args:
            video_path: Path to video file
            activity_class: Activity class name
        """
        if activity_class not in config.ACTIVITY_CLASSES:
            print(f"Error: Unknown activity class: {activity_class}")
            return
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video: {video_path}")
            return
        
        output_dir = self.output_dir / activity_class
        frame_count = 0
        saved_count = 0
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_rate = max(1, total_frames // 100)  # Sample ~100 frames
        
        print(f"\nProcessing: {video_path}")
        print(f"Class: {activity_class}")
        print(f"Total frames: {total_frames}")
        print(f"Sample rate: 1/{sample_rate}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % sample_rate == 0:
                filename = f"{activity_class}_{Path(video_path).stem}_{saved_count:05d}.jpg"
                filepath = output_dir / filename
                cv2.imwrite(str(filepath), frame)
                saved_count += 1
            
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"Progress: {frame_count}/{total_frames} ({frame_count/total_frames*100:.1f}%)", end='\r')
        
        cap.release()
        print(f"\n✅ Saved {saved_count} frames to {output_dir}")
    
    def print_statistics(self):
        """Print collection statistics"""
        print("\nCollection Statistics:")
        print("-" * 40)
        
        total = 0
        for activity in config.ACTIVITY_CLASSES:
            activity_dir = self.output_dir / activity
            count = len(list(activity_dir.glob('*.jpg')))
            total += count
            print(f"  {activity:15s}: {count:6d} images")
        
        print("-" * 40)
        print(f"  {'TOTAL':15s}: {total:6d} images")
        print(f"\nData saved to: {self.output_dir}")
    
    def augment_existing_data(self, augment_factor: int = 3):
        """
        Apply augmentation to existing images to increase dataset size
        Args:
            augment_factor: Number of augmented versions per image
        """
        import albumentations as A
        
        transform = A.Compose([
            A.Rotate(limit=15, p=0.7),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.3),
            A.Blur(blur_limit=3, p=0.3),
        ])
        
        print("\nAugmenting existing data...")
        
        for activity in config.ACTIVITY_CLASSES:
            activity_dir = self.output_dir / activity
            images = list(activity_dir.glob('*.jpg'))
            
            print(f"\nProcessing {activity}: {len(images)} images")
            
            for img_path in images:
                image = cv2.imread(str(img_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                for i in range(augment_factor):
                    augmented = transform(image=image)
                    aug_image = augmented['image']
                    aug_image = cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
                    
                    aug_filename = f"{img_path.stem}_aug{i}{img_path.suffix}"
                    aug_path = activity_dir / aug_filename
                    cv2.imwrite(str(aug_path), aug_image)
            
            print(f"  ✅ Created {len(images) * augment_factor} augmented images")

def main():
    """Main data collection interface"""
    print("="*60)
    print("PHONE USAGE DETECTION - DATA COLLECTION")
    print("="*60)
    
    output_dir = config.RAW_DATA_DIR
    collector = DataCollector(output_dir)
    
    print("\nOptions:")
    print("1. Collect from webcam (interactive)")
    print("2. Extract from video file")
    print("3. View statistics")
    print("4. Augment existing data")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        duration = int(input("Duration per class (seconds, default 60): ") or "60")
        collector.collect_from_webcam(duration_per_class=duration)
    
    elif choice == '2':
        video_path = input("Enter video path: ").strip()
        print("\nAvailable classes:")
        for i, activity in enumerate(config.ACTIVITY_CLASSES):
            print(f"  {i+1}. {activity}")
        
        class_idx = int(input(f"Enter class number (1-{len(config.ACTIVITY_CLASSES)}): ")) - 1
        activity = config.ACTIVITY_CLASSES[class_idx]
        
        collector.collect_from_video(video_path, activity)
    
    elif choice == '3':
        collector.print_statistics()
    
    elif choice == '4':
        factor = int(input("Augmentation factor (default 3): ") or "3")
        collector.augment_existing_data(augment_factor=factor)
        collector.print_statistics()
    
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
