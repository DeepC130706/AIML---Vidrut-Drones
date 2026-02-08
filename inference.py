"""
Real-time Phone Usage Detection
Processes video or webcam feed to detect phone usage activities
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import time
from pathlib import Path
import config
from src.phone_detector import PhoneDetector
from src.activity_classifier import ActivityClassifier

class PhoneUsageDetector:
    """Real-time phone usage detection system"""
    
    def __init__(self, 
                 phone_detector_path: str = None,
                 classifier_path: str = None):
        """
        Initialize the detection system
        Args:
            phone_detector_path: Path to YOLO model
            classifier_path: Path to activity classifier
        """
        print("Initializing Phone Usage Detector...")
        
        # Initialize phone detector
        self.phone_detector = PhoneDetector(phone_detector_path)
        print("✓ Phone detector loaded")
        
        # Initialize activity classifier
        self.classifier = ActivityClassifier()
        if classifier_path and Path(classifier_path).exists():
            self.classifier.load_model(classifier_path)
            print("✓ Activity classifier loaded")
        else:
            print("⚠ Activity classifier not found. Using random predictions.")
            self.classifier = None
        
        # Performance tracking
        self.fps = 0
        self.frame_times = []
    
    def preprocess_crop(self, crop: np.ndarray) -> np.ndarray:
        """Preprocess cropped image for classification"""
        # Resize to classifier input size
        input_size = config.CLASSIFIER_CONFIG['input_size']
        resized = cv2.resize(crop, input_size)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        normalized = rgb.astype(np.float32) / 255.0
        
        return normalized
    
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame
        Returns: (annotated_frame, detections, activities)
        """
        start_time = time.time()
        
        # Detect persons and phones
        detections = self.phone_detector.detect(frame)
        pairs = self.phone_detector.get_person_phone_pairs(detections)
        
        # Extract person crops and classify activities
        crops = self.phone_detector.extract_person_crops(frame, pairs)
        
        activities = []
        for crop, metadata in crops:
            if self.classifier:
                # Preprocess and predict
                processed_crop = self.preprocess_crop(crop)
                class_id, confidence, probs = self.classifier.predict(processed_crop)
                
                activity = {
                    'class_id': class_id,
                    'class_name': config.ACTIVITY_CLASSES[class_id],
                    'confidence': float(confidence),
                    'bbox': metadata['bbox'],
                    'phone_bbox': metadata['phone_bbox']
                }
            else:
                # Placeholder when classifier not available
                activity = {
                    'class_id': 0,
                    'class_name': 'unknown',
                    'confidence': 0.0,
                    'bbox': metadata['bbox'],
                    'phone_bbox': metadata['phone_bbox']
                }
            
            activities.append(activity)
        
        # Annotate frame
        annotated_frame = self.annotate_frame(frame, activities)
        
        # Update FPS
        self.frame_times.append(time.time() - start_time)
        if len(self.frame_times) > 30:
            self.frame_times.pop(0)
        self.fps = 1.0 / np.mean(self.frame_times) if self.frame_times else 0
        
        return annotated_frame, detections, activities
    
    def annotate_frame(self, frame: np.ndarray, activities: list) -> np.ndarray:
        """Draw annotations on frame"""
        annotated = frame.copy()
        
        for activity in activities:
            bbox = activity['bbox']
            phone_bbox = activity['phone_bbox']
            
            x1, y1, x2, y2 = map(int, bbox)
            px1, py1, px2, py2 = map(int, phone_bbox)
            
            # Determine color based on activity
            color_map = {
                'no_phone': (128, 128, 128),    # Gray
                'calling': (255, 0, 0),         # Blue
                'texting': (0, 255, 0),         # Green
                'browsing': (0, 165, 255),      # Orange
                'selfie': (255, 0, 255),        # Magenta
                'holding': (255, 255, 0),       # Cyan
                'unknown': (128, 128, 128)      # Gray
            }
            
            color = color_map.get(activity['class_name'], (255, 255, 255))
            
            # Draw person bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Draw phone bounding box
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 255, 255), 2)
            
            # Draw label background
            label = f"{activity['class_name']}: {activity['confidence']:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
            )
            
            cv2.rectangle(
                annotated,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 10, y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
        
        # Draw FPS
        fps_text = f"FPS: {self.fps:.1f}"
        cv2.putText(
            annotated,
            fps_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        # Draw legend
        legend_y = 60
        for i, (activity_name, color) in enumerate(color_map.items()):
            cv2.rectangle(
                annotated,
                (10, legend_y + i*30),
                (30, legend_y + i*30 + 20),
                color,
                -1
            )
            cv2.putText(
                annotated,
                activity_name,
                (40, legend_y + i*30 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )
        
        return annotated
    
    def process_video(self, 
                     video_path: str = None,
                     output_path: str = None,
                     display: bool = True):
        """
        Process video file or webcam
        Args:
            video_path: Path to video file (None for webcam)
            output_path: Path to save output video
            display: Whether to display video while processing
        """
        # Open video source
        if video_path is None:
            cap = cv2.VideoCapture(0)  # Webcam
            source_name = "Webcam"
        else:
            cap = cv2.VideoCapture(video_path)
            source_name = Path(video_path).name
        
        if not cap.isOpened():
            print(f"Error: Could not open {source_name}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nProcessing: {source_name}")
        print(f"Resolution: {width}x{height}")
        print(f"FPS: {fps}")
        if video_path:
            print(f"Total frames: {total_frames}")
        
        # Setup video writer
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                annotated_frame, detections, activities = self.process_frame(frame)
                
                # Save frame
                if output_path:
                    out.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Phone Usage Detection', annotated_frame)
                    
                    # Handle key presses
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\nStopping detection...")
                        break
                    elif key == ord('s'):
                        # Save screenshot
                        screenshot_path = config.OUTPUTS_DIR / f'screenshot_{frame_count}.jpg'
                        cv2.imwrite(str(screenshot_path), annotated_frame)
                        print(f"Screenshot saved: {screenshot_path}")
                
                frame_count += 1
                
                # Progress update
                if video_path and frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progress: {progress:.1f}% ({frame_count}/{total_frames})", end='\r')
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            if output_path:
                out.release()
            if display:
                cv2.destroyAllWindows()
            
            print(f"\n\nProcessing complete!")
            print(f"Processed {frame_count} frames")
            print(f"Average FPS: {self.fps:.2f}")
            
            if output_path:
                print(f"Output saved to: {output_path}")

def main():
    """Main entry point"""
    print("="*60)
    print("PHONE USAGE DETECTION - REAL-TIME INFERENCE")
    print("="*60)
    
    # Initialize detector
    detector = PhoneUsageDetector(
        classifier_path=str(config.ACTIVITY_CLASSIFIER_PATH)
    )
    
    print("\nOptions:")
    print("1. Process webcam (real-time)")
    print("2. Process video file")
    print("3. Process image")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        # Webcam
        output_path = config.OUTPUTS_DIR / 'webcam_output.mp4'
        print("\nStarting webcam detection...")
        print("Press 'q' to quit, 's' to save screenshot")
        detector.process_video(
            video_path=None,
            output_path=str(output_path),
            display=True
        )
    
    elif choice == '2':
        # Video file
        video_path = input("Enter video file path: ").strip()
        if Path(video_path).exists():
            output_path = config.OUTPUTS_DIR / f'processed_{Path(video_path).name}'
            detector.process_video(
                video_path=video_path,
                output_path=str(output_path),
                display=True
            )
        else:
            print(f"Error: Video file not found: {video_path}")
    
    elif choice == '3':
        # Image
        image_path = input("Enter image file path: ").strip()
        if Path(image_path).exists():
            image = cv2.imread(image_path)
            annotated, _, activities = detector.process_frame(image)
            
            # Save result
            output_path = config.OUTPUTS_DIR / f'processed_{Path(image_path).name}'
            cv2.imwrite(str(output_path), annotated)
            
            # Display
            cv2.imshow('Result', annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
            print(f"\nDetected activities: {len(activities)}")
            for i, act in enumerate(activities, 1):
                print(f"  {i}. {act['class_name']} ({act['confidence']:.2%})")
            print(f"\nOutput saved to: {output_path}")
        else:
            print(f"Error: Image file not found: {image_path}")
    
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
