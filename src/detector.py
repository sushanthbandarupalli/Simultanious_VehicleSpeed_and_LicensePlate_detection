# src/detector.py
from ultralytics import YOLO


class YoloDetector:
    def __init__(self, model_path, confidence=0.3):
        """
        Initialize YOLO detector
        
        Args:
            model_path (str): Path to YOLO model
            confidence (float): Confidence threshold (0.0-1.0)
        """
        self.model = YOLO(model_path)
        # Vehicle classes to detect
        self.classList = ["car", "truck", "motorcycle", "bus"]
        self.confidence = confidence
        print(f"✅ YoloDetector initialized with confidence: {confidence}")

    def detect(self, image):
        """
        Detect vehicles in image
        
        Args:
            image: Input frame/image
            
        Returns:
            List of detections in format: ((x, y, w, h), class_id, confidence, class_name)
        """
        results = self.model.predict(image, conf=self.confidence, verbose=False)
        result = results[0]
        detections = self.make_detections(result)
        return detections

    def make_detections(self, result):
        """
        Convert YOLO results to detection format
        
        Args:
            result: YOLO prediction result
            
        Returns:
            List of tuples: ((x, y, w, h), class_id, confidence, class_name)
        """
        boxes = result.boxes
        detections = []
        
        for box in boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Convert to (x, y, width, height) format
            w, h = x2 - x1, y2 - y1
            
            # Get class info
            class_number = int(box.cls[0])
            class_name = result.names[class_number]
            
            # Filter only vehicle classes
            if class_name not in self.classList:
                continue
            
            # Get confidence
            conf = float(box.conf[0])
            
            # Format: ((x, y, w, h), class_id, confidence, class_name)
            detections.append(((x1, y1, w, h), class_number, conf, class_name))
        
        return detections
