#!/usr/bin/env python3
"""
Real-time detection script using trained YOLOv8 model for reflective vest detection.
Uses PC camera for live inference.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time
import argparse
from pathlib import Path

class RealTimeDetector:
    def __init__(self, model_path="runs/detect_reflective_vest/weights/best.pt", 
                 confidence_threshold=0.5, camera_index=0, enable_distance=True):
        """
        Initialize the real-time detector.
        
        Args:
            model_path: Path to the trained YOLOv8 model weights
            confidence_threshold: Minimum confidence for detections
            camera_index: Index of the camera to use (default 0 for built-in camera)
            enable_distance: Enable distance estimation
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.camera_index = camera_index
        self.enable_distance = enable_distance
        
        # Load the trained model
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Initialize camera
        self.cap = None
        self.setup_camera()
        
        # Class names from your training
        self.class_names = {0: 'gilet_reflechissant', 1: 'pas_gilet_reflechissant'}
        
        # Colors for visualization (BGR format for OpenCV)
        self.colors = {
            0: (0, 255, 0),    # Green for reflective vest
            1: (0, 0, 255)      # Red for no reflective vest
        }
        
        # Distance estimation parameters
        # Known real-world width of a reflective vest in meters
        self.known_width = 0.5  # Average width of a reflective vest
        # Focal length of the camera (calibrated)
        self.focal_length = 800  # Default value, can be calibrated
        
    def setup_camera(self):
        """Setup the camera capture."""
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.camera_index}")
        
        # Set camera properties for better performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print(f"Camera {self.camera_index} initialized successfully")
        
    def calculate_distance(self, pixel_width):
        """
        Calculate distance from camera based on object pixel width.
        
        Args:
            pixel_width: Width of object in pixels
            
        Returns:
            distance: Estimated distance in meters
        """
        if pixel_width <= 0:
            return float('inf')
        
        # Distance = (Known Width * Focal Length) / Pixel Width
        distance = (self.known_width * self.focal_length) / pixel_width
        return distance
    
    def calibrate_focal_length(self, known_distance, known_pixel_width):
        """
        Calibrate focal length using a known distance and object width.
        
        Args:
            known_distance: Known distance from camera to object (meters)
            known_pixel_width: Width of object in pixels at that distance
        """
        if known_pixel_width > 0:
            self.focal_length = (known_pixel_width * known_distance) / self.known_width
            print(f"Focal length calibrated to: {self.focal_length:.2f}")
    
    def process_frame(self, frame):
        """
        Process a single frame for detection.
        
        Args:
            frame: Input frame from camera
            
        Returns:
            frame: Frame with detections drawn
            results: Detection results
        """
        # Run inference
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        # Process results and draw on frame
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Get confidence and class
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Calculate pixel width and distance if enabled
                    pixel_width = x2 - x1
                    distance_text = ""
                    if self.enable_distance:
                        distance = self.calculate_distance(pixel_width)
                        distance_text = f" | Distance: {distance:.2f}m"
                    
                    # Get class name and color
                    class_name = self.class_names.get(cls, f"Class_{cls}")
                    color = self.colors.get(cls, (255, 255, 255))
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with confidence and distance
                    label = f"{class_name}: {conf:.2f}{distance_text}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    
                    # Draw background for label
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), color, -1)
                    
                    # Draw text
                    cv2.putText(frame, label, (x1, y1 - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame, results
    
    def run(self):
        """Run the real-time detection loop."""
        print("Starting real-time detection...")
        print("Press 'q' to quit, 's' to save a screenshot")
        
        fps_counter = 0
        fps_start_time = time.time()
        
        try:
            while True:
                # Read frame from camera
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break
                
                # Process frame for detection
                processed_frame, results = self.process_frame(frame)
                
                # Calculate FPS
                fps_counter += 1
                if fps_counter >= 10:
                    fps = fps_counter / (time.time() - fps_start_time)
                    fps_counter = 0
                    fps_start_time = time.time()
                    
                    # Draw FPS on frame
                    cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Display the frame
                cv2.imshow("Reflective Vest Detection", processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    timestamp = int(time.time())
                    screenshot_path = f"screenshot_{timestamp}.jpg"
                    cv2.imwrite(screenshot_path, processed_frame)
                    print(f"Screenshot saved: {screenshot_path}")
                    
        except KeyboardInterrupt:
            print("\nDetection stopped by user")
        except Exception as e:
            print(f"Error during detection: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        if self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Cleanup completed")

def main():
    """Main function to run the real-time detection."""
    parser = argparse.ArgumentParser(description="Real-time reflective vest detection")
    parser.add_argument("--model", type=str, 
                       default="runs/detect_reflective_vest/weights/best.pt",
                       help="Path to trained model weights")
    parser.add_argument("--confidence", type=float, default=0.5,
                       help="Confidence threshold for detections")
    parser.add_argument("--camera", type=int, default=0,
                       help="Camera index (0 for built-in camera)")
    parser.add_argument("--no-distance", action="store_true",
                       help="Disable distance estimation")
    parser.add_argument("--calibrate", type=float, nargs=2, metavar=("DISTANCE", "PIXEL_WIDTH"),
                       help="Calibrate focal length with known distance (meters) and pixel width")
    
    args = parser.parse_args()
    
    # Check if model file exists
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model file not found at {model_path}")
        print("Please make sure you have trained the model and the weights file exists.")
        return
    
    try:
        # Create and run detector
        detector = RealTimeDetector(
            model_path=str(model_path),
            confidence_threshold=args.confidence,
            camera_index=args.camera,
            enable_distance=not args.no_distance
        )
        
        # Calibrate if parameters provided
        if args.calibrate:
            known_distance, known_pixel_width = args.calibrate
            detector.calibrate_focal_length(known_distance, known_pixel_width)
            print("Calibration complete. Starting detection...")
        else:
            print("Starting detection (use --calibrate to improve distance accuracy)...")
        
        detector.run()
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your camera is connected and not being used by another application.")

if __name__ == "__main__":
    main()
