import cv2
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ultralytics import YOLO

from .detector import YoloDetector
from .logger import VehicleLogger
from .speed_estimate import SpeedEstimator
from .tracker import Tracker
from .utils import detect_and_read_plate


SPEED_LIMITS = {
    "car": 80,
    "truck": 60,
    "bus": 60,
    "motorcycle": 70,
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANPR_PATH = os.path.join(BASE_DIR, "..", "models", "ANPR.pt")
YOLO_PATH = os.path.join(BASE_DIR, "..", "models", "yolo11n.pt")


def _normalize_plate_text(text: str) -> str:
    if not text:
        return ""
    cleaned = "".join(ch for ch in text.upper() if ch.isalnum())
    if len(cleaned) < 5:
        return ""
    return cleaned


def _majority_vote(values):
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def process_video(input_video, output_video, output_csv):

    print("🚀 Starting video processing...")

    vehicle_detector = YoloDetector(model_path=YOLO_PATH, confidence=0.25)
    anpr_model = YOLO(ANPR_PATH)
    tracker = Tracker()

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        print("❌ Could not open video.")
        return

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    speed_estimator = SpeedEstimator(ppm=10, fps=fps)
    logger = VehicleLogger(filepath=output_csv)

    # THREAD POOL FOR OCR
    ocr_executor = ThreadPoolExecutor(max_workers=2)
    ocr_futures = {}

    frame_count = 0
    vehicle_ids_seen = set()

    best_plate = {}
    class_votes = {}
    speed_ema = {}

    OCR_EVERY_N_FRAMES = 15
    MIN_OCR_CONF = 0.35

    logged_vehicle_ids = set()
    first_seen_frame = {}

    MIN_FRAMES_BEFORE_LOG = 15

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        detections = vehicle_detector.detect(frame)

        deepsort_detections = []

        for det in detections:
            bbox, _class_id, conf, class_name = det
            x, y, w, h = bbox
            deepsort_detections.append(([x, y, w, h], float(conf), class_name))

        tracking_ids, tracked_boxes = tracker.track(deepsort_detections, frame)

        detection_classes_by_index = [d[3] for d in detections]

        for idx, (tracking_id, bbox) in enumerate(zip(tracking_ids, tracked_boxes)):

            x1, y1, x2, y2 = map(int, bbox)

            vehicle_ids_seen.add(tracking_id)

            if tracking_id not in first_seen_frame:
                first_seen_frame[tracking_id] = frame_count

            if idx < len(detection_classes_by_index):
                class_votes.setdefault(tracking_id, []).append(
                    detection_classes_by_index[idx]
                )

            voted_class = _majority_vote(class_votes.get(tracking_id, [])) or "car"

            raw_speed = speed_estimator.estimate_speed(
                tracking_id, (x1, y1, x2, y2), frame_count
            )

            prev_ema = speed_ema.get(tracking_id)

            speed_ema[tracking_id] = (
                raw_speed if prev_ema is None else (0.2 * raw_speed + 0.8 * prev_ema)
            )

            speed_kmh = speed_ema[tracking_id]

            speed_limit = SPEED_LIMITS.get(voted_class, 80)

            if speed_kmh > speed_limit:
                color = (0, 0, 255)
                status = "OVERSPEED"
            else:
                color = (0, 255, 0)
                status = "NORMAL"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            label = f"ID:{tracking_id} {voted_class.upper()} {speed_kmh:.1f}km/h"

            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )

            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)

            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            plate_text = ""
            plate_conf = 0.0

            prev_best = best_plate.get(tracking_id)

            if prev_best:
                plate_text = prev_best["text"]
                plate_conf = prev_best["conf"]

            # SUBMIT OCR JOB
            if frame_count % OCR_EVERY_N_FRAMES == 0 and tracking_id not in ocr_futures:

                future = ocr_executor.submit(
                    detect_and_read_plate,
                    frame.copy(),
                    (x1, y1, x2, y2),
                    anpr_model,
                )

                ocr_futures[tracking_id] = future

            # CHECK OCR RESULT
            future = ocr_futures.get(tracking_id)

            if future and future.done():

                plates = future.result()

                for plate in plates:

                    (px1, py1, px2, py2) = plate["bbox"]
                    raw_text = plate["text"]
                    conf = float(plate["conf"])

                    cv2.rectangle(
                        frame,
                        (px1, py1),
                        (px2, py2),
                        (255, 0, 0),
                        2,
                    )

                    normalized = _normalize_plate_text(raw_text)

                    if normalized and conf >= MIN_OCR_CONF:

                        current_best = best_plate.get(tracking_id)

                        if current_best is None or conf > current_best["conf"]:

                            best_plate[tracking_id] = {
                                "text": normalized,
                                "conf": conf,
                            }

                del ocr_futures[tracking_id]

            updated_best = best_plate.get(tracking_id)

            if updated_best:
                plate_text = updated_best["text"]
                plate_conf = updated_best["conf"]

            if plate_text:
                cv2.putText(
                    frame,
                    plate_text,
                    (x1, y2 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2,
                )

            if tracking_id not in logged_vehicle_ids:

                frames_alive = frame_count - first_seen_frame.get(
                    tracking_id, frame_count
                )

                has_good_plate = bool(plate_text) and plate_conf >= MIN_OCR_CONF
                speed_stable = frames_alive >= MIN_FRAMES_BEFORE_LOG

                if has_good_plate and speed_stable:

                    logger.log(
                        frame_no=frame_count,
                        vehicle_id=tracking_id,
                        vehicle_class=voted_class,
                        plate=plate_text,
                        conf=plate_conf,
                        speed_kmh=speed_kmh,
                        overspeed_status=status,
                    )

                    logged_vehicle_ids.add(tracking_id)

        out.write(frame)

        if frame_count % 30 == 0:

            print(
                f"📊 Frame {frame_count}: {len(detections)} detected, {len(vehicle_ids_seen)} vehicles"
            )

    cap.release()
    out.release()
    ocr_executor.shutdown()

    print("✅ Processing complete")
    print(f"Frames processed: {frame_count}")
    print(f"Vehicles detected: {len(vehicle_ids_seen)}")

def process_video_with_callback(input_video, output_video, output_csv, frame_callback):
    """
    Runs the same processing pipeline as process_video,
    but also streams frames using a callback (for WebRTC).
    """

    import cv2
    import os
    print(f"Starting processing: {input_video}")

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise RuntimeError("Could not open video")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    # Import your pipeline components
    from .detector import YoloDetector
    from .tracker import Tracker
    from .speed_estimate import SpeedEstimator
    from .logger import VehicleLogger
# Load YOLO vehicle detector
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    YOLO_PATH = os.path.join(BASE_DIR, "..", "models", "yolo11n.pt")

    vehicle_detector = YoloDetector(model_path=YOLO_PATH, confidence=0.25)
    tracker = Tracker()
    speed_estimator = SpeedEstimator(ppm=10, fps=fps)
    logger = VehicleLogger(filepath=output_csv)
    frame_count = 0

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        detections = vehicle_detector.detect(frame)

        deepsort_detections = []

        for det in detections:
            bbox, _class_id, conf, class_name = det
            x, y, w, h = bbox
            deepsort_detections.append(([x, y, w, h], float(conf), class_name))

        tracking_ids, tracked_boxes = tracker.track(deepsort_detections, frame)

        for tracking_id, bbox in zip(tracking_ids, tracked_boxes):

            x1, y1, x2, y2 = map(int, bbox)

            speed_kmh = speed_estimator.estimate_speed(
                tracking_id,
                (x1, y1, x2, y2),
                frame_count
            )

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            label = f"ID:{tracking_id} {speed_kmh:.1f}km/h"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,255,255),
                2
            )
            logger.log(
                frame_no=frame_count,
                vehicle_id=tracking_id,
                vehicle_class="vehicle",
                plate="",
                conf=0.0,
                speed_kmh=speed_kmh,
                overspeed_status="NORMAL"
            )
        # Send frame to WebRTC
        if frame_callback:
            frame_callback(frame, frame_count, len(tracking_ids))

        # Save output video
        out.write(frame)

        if frame_count % 30 == 0:
            print(f"Processed frame {frame_count}")

    cap.release()
    out.release()

    print("Processing finished.")

if __name__ == "__main__":

    input_video = "../input_videos/test_video.mp4"
    output_video = "../output/detection_output.mp4"
    output_csv = "../output/vehicle_log.csv"

    process_video(input_video, output_video, output_csv)