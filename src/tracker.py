# src/tracker.py
from deep_sort_realtime.deepsort_tracker import DeepSort


class Tracker:
    def __init__(self):
        """
        Initialize DeepSORT tracker with optimized parameters
        """
        self.object_tracker = DeepSort(
            max_age=30,              # Keep tracks for 30 frames without detection
            n_init=3,                # Minimum detections to confirm track
            nms_max_overlap=0.3,     # Non-maximum suppression threshold
            max_cosine_distance=0.3, # Feature matching threshold
            nn_budget=None,          # No limit on feature samples
            override_track_class=None,
            embedder="mobilenet",    # Use MobileNet for feature extraction
            half=True,               # Use half precision for speed
            bgr=True,                # Input is in BGR format
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )
        print("✅ Tracker initialized with DeepSORT")
    
    def track(self, detections, frame):
        """
        Track objects using DeepSORT
        
        Args:
            detections: List in format [([x, y, w, h], conf, class_name), ...]
                       OR [[x, y, w, h, conf, class_name], ...]
            frame: Current video frame (numpy array)
            
        Returns:
            tracking_ids: List of tracking IDs
            boxes: List of bounding boxes in (x1, y1, x2, y2) format
        """
        if not detections:
            # No detections, update tracker with empty list
            tracks = self.object_tracker.update_tracks([], frame=frame)
            return [], []
        
        # Convert detections to DeepSORT format
        deepsort_format = []
        
        for det in detections:
            # Handle both formats
            if isinstance(det, (list, tuple)) and len(det) >= 3:
                # Format 1: ([x, y, w, h], conf, class_name) - PREFERRED
                if isinstance(det[0], (list, tuple)) and len(det[0]) == 4:
                    bbox = det[0]
                    conf = float(det[1])
                    class_name = det[2] if len(det) > 2 else 'unknown'
                    
                    x, y, w, h = bbox
                    deepsort_format.append(([int(x), int(y), int(w), int(h)], conf, class_name))
                
                # Format 2: [x, y, w, h, conf, class_name] - LEGACY
                elif len(det) >= 6:
                    x, y, w, h = det[0], det[1], det[2], det[3]
                    conf = float(det[4])
                    class_name = det[5] if len(det) > 5 else 'unknown'
                    
                    deepsort_format.append(([int(x), int(y), int(w), int(h)], conf, class_name))
        
        if not deepsort_format:
            return [], []
        
        # Update tracks with detections
        try:
            tracks = self.object_tracker.update_tracks(deepsort_format, frame=frame)
        except Exception as e:
            print(f"⚠️ Tracker error: {e}")
            return [], []
        
        # Extract confirmed tracks
        tracking_ids = []
        boxes = []
        
        for track in tracks:
            # Only return confirmed tracks
            if not track.is_confirmed():
                continue
            
            tracking_ids.append(track.track_id)
            
            # Get bounding box in (left, top, right, bottom) format
            ltrb = track.to_ltrb()  # Returns [x1, y1, x2, y2]
            boxes.append(ltrb)
        
        return tracking_ids, boxes
    
    def reset(self):
        """Reset the tracker (clear all tracks)"""
        self.object_tracker = DeepSort(
            max_age=30,
            n_init=3,
            nms_max_overlap=0.3,
            max_cosine_distance=0.3,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )
        print("🔄 Tracker reset")
