import cv2
from collections import defaultdict, deque, Counter

from .plate_reader import read_plate


class PlateBuffer:
    """
    Temporal buffer for plate OCR results.
    Stores last N results per track_id and performs majority voting.
    """

    def __init__(self, max_history=10):
        self.max_history = max_history
        self.buffer = defaultdict(lambda: deque(maxlen=max_history))

    def add(self, track_id, plate_text):
        """Add OCR result for a vehicle."""
        if plate_text:
            self.buffer[track_id].append(plate_text)

    def get_best(self, track_id):
        """
        Return majority-voted plate for the vehicle.
        """
        history = self.buffer.get(track_id)

        if not history:
            return None

        counts = Counter(history)
        best_plate, votes = counts.most_common(1)[0]

        # Require strong majority to avoid noise
        if votes >= max(3, len(history) // 2):
            return best_plate

        return None


# Global plate buffer instance
plate_buffer = PlateBuffer(max_history=10)


def detect_and_read_plate(frame, vehicle_bbox, anpr_model, track_id=None, conf=0.5):
    """
    Detects number plate inside a vehicle bbox and reads text using OCR.
    Applies temporal voting to stabilize plate detection.

    Args:
        frame (numpy.ndarray): Full frame (BGR).
        vehicle_bbox (tuple): Vehicle bounding box.
        anpr_model: YOLO ANPR model.
        track_id (int): Vehicle tracker ID.
        conf (float): Detection threshold.

    Returns:
        list of dict:
        [{"bbox": (x1,y1,x2,y2), "text": str, "conf": float}]
    """

    x1, y1, x2, y2 = map(int, vehicle_bbox)

    vehicle_crop = frame[y1:y2, x1:x2]

    if vehicle_crop.size == 0:
        return []

    plate_results = anpr_model.predict(vehicle_crop, conf=conf)

    plates_info = []

    for r in plate_results:

        for plate in r.boxes:

            px1, py1, px2, py2 = map(int, plate.xyxy[0])

            plate_x1 = x1 + px1
            plate_y1 = y1 + py1
            plate_x2 = x1 + px2
            plate_y2 = y1 + py2

            text, ocr_conf = read_plate(
                frame,
                (plate_x1, plate_y1, plate_x2, plate_y2),
            )

            # Add result to temporal buffer
            if track_id is not None and text:
                plate_buffer.add(track_id, text)
                voted_text = plate_buffer.get_best(track_id)
            else:
                voted_text = text

            plates_info.append(
                {
                    "bbox": (plate_x1, plate_y1, plate_x2, plate_y2),
                    "text": voted_text if voted_text else text,
                    "conf": ocr_conf,
                }
            )

    return plates_info