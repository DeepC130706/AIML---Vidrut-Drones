"""
Simple Phone Detection Test Script
Tests whether the system can detect phones in images/webcam

This script uses pre-trained YOLOv8 model (no training needed!)
"""

import cv2
import numpy as np
from ultralytics import YOLO
import sys

class SimplePhoneDetector:
    """Simple phone detector using YOLOv8"""
    
    def __init__(self):
        print("Initializing Phone Detector...")
        print("Downloading YOLOv8 model (first time only)...")
        
        # Load pre-trained YOLOv8 model
        self.model = YOLO('yolov8n.pt')
        
        # COCO dataset class IDs
        self.PERSON_CLASS = 0
        self.CELL_PHONE_CLASS = 67
        
        # Class names
        self.class_names = self.model.names
        
        print("✓ Model loaded successfully!")
        print(f"✓ Can detect {len(self.class_names)} object types")
        print(f"✓ Person class ID: {self.PERSON_CLASS}")
        print(f"✓ Cell phone class ID: {self.CELL_PHONE_CLASS}")
    
    def detect_phone(self, image, conf_threshold=0.5):
        """
        Detect phones in an image
        Returns: list of detections with confidence scores
        """
        # Run detection
        results = self.model(image, conf=conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                detection = {
                    'class_id': class_id,
                    'class_name': self.class_names[class_id],
                    'confidence': confidence,
                    'bbox': bbox,
                    'is_person': class_id == self.PERSON_CLASS,
                    'is_phone': class_id == self.CELL_PHONE_CLASS
                }
                detections.append(detection)
        
        return detections
    
    def draw_detections(self, image, detections):
        """Draw bounding boxes and labels on image"""
        img = image.copy()
        
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            # Choose color based on object type
            if det['is_phone']:
                color = (0, 0, 255)  # Red for phone
                label_bg = (0, 0, 200)
            elif det['is_person']:
                color = (0, 255, 0)  # Green for person
                label_bg = (0, 200, 0)
            else:
                color = (255, 255, 0)  # Cyan for other objects
                label_bg = (200, 200, 0)
            
            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Create label
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            
            # Get label size
            (label_w, label_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw label background
            cv2.rectangle(
                img,
                (x1, y1 - label_h - 10),
                (x1 + label_w + 10, y1),
                label_bg,
                -1
            )
            
            # Draw label text
            cv2.putText(
                img,
                label,
                (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        return img
    
    def test_image(self, image_path):
        """Test detection on a single image"""
        print(f"\n{'='*60}")
        print(f"Testing image: {image_path}")
        print(f"{'='*60}")
        
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            print(f"✗ Error: Could not load image: {image_path}")
            return
        
        print(f"✓ Image loaded: {img.shape[1]}x{img.shape[0]} pixels")
        
        # Detect
        print("Running detection...")
        detections = self.detect_phone(img)
        
        # Count phones and persons
        num_phones = sum(1 for d in detections if d['is_phone'])
        num_persons = sum(1 for d in detections if d['is_person'])
        num_other = len(detections) - num_phones - num_persons
        
        print(f"\n📊 Detection Results:")
        print(f"  📱 Phones detected: {num_phones}")
        print(f"  👤 Persons detected: {num_persons}")
        print(f"  📦 Other objects: {num_other}")
        print(f"  📋 Total detections: {len(detections)}")
        
        if detections:
            print(f"\n🔍 Detailed detections:")
            for i, det in enumerate(detections, 1):
                icon = "📱" if det['is_phone'] else "👤" if det['is_person'] else "📦"
                print(f"  {i}. {icon} {det['class_name']}: {det['confidence']:.1%}")
        
        # Draw and display
        result_img = self.draw_detections(img, detections)
        
        # Display
        cv2.imshow('Phone Detection Result', result_img)
        print(f"\n✓ Displaying result (press any key to close)")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Save result
        output_path = f"result_{image_path.split('/')[-1]}"
        cv2.imwrite(output_path, result_img)
        print(f"✓ Saved result to: {output_path}")
        
        # Final verdict
        print(f"\n{'='*60}")
        if num_phones > 0:
            print(f"✅ YES! {num_phones} phone(s) detected in the image!")
        else:
            print(f"❌ No phones detected in this image.")
        print(f"{'='*60}\n")
    
    def test_webcam(self):
        """Test detection on webcam feed"""
        print(f"\n{'='*60}")
        print("WEBCAM PHONE DETECTION TEST")
        print(f"{'='*60}")
        print("\nInstructions:")
        print("  - Show your phone to the camera")
        print("  - Press 'q' to quit")
        print("  - Press 's' to save a screenshot")
        print("\nStarting webcam...\n")
        
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("✗ Error: Could not open webcam")
            return
        
        screenshot_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect
            detections = self.detect_phone(frame)
            
            # Count phones
            num_phones = sum(1 for d in detections if d['is_phone'])
            num_persons = sum(1 for d in detections if d['is_person'])
            
            # Draw detections
            result = self.draw_detections(frame, detections)
            
            # Add status text
            status = f"Phones: {num_phones} | Persons: {num_persons}"
            cv2.putText(
                result,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0) if num_phones > 0 else (128, 128, 128),
                2
            )
            
            # Add verdict
            if num_phones > 0:
                verdict = "PHONE DETECTED!"
                color = (0, 255, 0)
            else:
                verdict = "No phone detected"
                color = (128, 128, 128)
            
            cv2.putText(
                result,
                verdict,
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )
            
            # Display
            cv2.imshow('Webcam Phone Detection', result)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f"screenshot_{screenshot_count}.jpg"
                cv2.imwrite(filename, result)
                print(f"✓ Saved screenshot: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Webcam test completed")
    
    def test_video(self, video_path):
        """Test detection on a video file"""
        print(f"\n{'='*60}")
        print(f"Testing video: {video_path}")
        print(f"{'='*60}")
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"✗ Error: Could not load video: {video_path}")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"✓ Video loaded: {total_frames} frames at {fps} FPS")
        print(f"Processing... (press 'q' to stop)")
        
        frame_count = 0
        phone_detected_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect
            detections = self.detect_phone(frame)
            num_phones = sum(1 for d in detections if d['is_phone'])
            
            if num_phones > 0:
                phone_detected_frames += 1
            
            # Draw
            result = self.draw_detections(frame, detections)
            
            # Add frame info
            info = f"Frame {frame_count}/{total_frames} | Phones: {num_phones}"
            cv2.putText(result, info, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('Video Phone Detection', result)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Summary
        print(f"\n📊 Video Analysis Summary:")
        print(f"  Total frames: {frame_count}")
        print(f"  Frames with phone: {phone_detected_frames}")
        print(f"  Detection rate: {phone_detected_frames/frame_count*100:.1f}%")


def main():
    """Main test interface"""
    print("\n" + "="*60)
    print("     PHONE DETECTION TEST - No Training Required!")
    print("="*60)
    print("\nThis uses YOLOv8's pre-trained weights to detect phones.")
    print("No custom training needed - ready to test immediately!")
    
    # Initialize detector
    detector = SimplePhoneDetector()
    
    print("\n" + "="*60)
    print("TEST OPTIONS")
    print("="*60)
    print("\n1. Test with WEBCAM (live detection)")
    print("2. Test with IMAGE file")
    print("3. Test with VIDEO file")
    print("4. Quick demo with sample")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        detector.test_webcam()
    
    elif choice == '2':
        image_path = input("Enter image path: ").strip()
        detector.test_image(image_path)
    
    elif choice == '3':
        video_path = input("Enter video path: ").strip()
        detector.test_video(video_path)
    
    elif choice == '4':
        print("\n📝 Demo mode:")
        print("Creating a sample test image...")
        
        # Create a simple test image with text
        img = np.ones((480, 640, 3), dtype=np.uint8) * 255
        cv2.putText(img, "Point your webcam at a phone", (50, 240),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.imwrite('demo.jpg', img)
        
        print("✓ Demo image created: demo.jpg")
        print("\nLet's test with webcam instead!")
        detector.test_webcam()
    
    else:
        print("\n✗ Invalid choice!")
        return
    
    print("\n" + "="*60)
    print("Test completed!")
    print("="*60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
