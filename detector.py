
import torch
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    TARGET_CLASSES,
    VEHICLE_CLASSES,
    PEDESTRIAN_CLASS,
    DEFAULT_CONFIDENCE,
    IMAGE_SIZE,
    DEVICE
)


class TrafficDetector:

    def __init__(self, confidence=DEFAULT_CONFIDENCE):

        self.confidence = confidence

        self.device = (
            DEVICE if torch.cuda.is_available() else "cpu"
        )

        self.load_model()

    def load_model(self):

        print(f"Loading YOLO model on device: {self.device}")

        self.model = YOLO(MODEL_PATH)
        self.model.to(self.device)

        print("YOLO model loaded successfully.")

    def update_confidence(self, confidence):
        self.confidence = confidence

    def reset_tracker(self):
        """
        Load a fresh model before processing a new video.
        This prevents tracker state from carrying over
        between separate video sessions.
        """
        self.load_model()

    def get_empty_counts(self):

        return {
            "pedestrians": 0,
            "cars": 0,
            "motorcycles": 0,
            "buses": 0,
            "trucks": 0,
            "vehicles": 0,
            "total": 0
        }

    def process_frame(self, frame):
        """
        Standard detection for individual images.
        """

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=IMAGE_SIZE,
            classes=list(TARGET_CLASSES.keys()),
            device=self.device,
            verbose=False
        )

        result = results[0]
        annotated_frame = result.plot()

        counts = self.get_empty_counts()
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                class_name = TARGET_CLASSES.get(
                    class_id, "Unknown"
                )

                counts["total"] += 1

                if class_id == PEDESTRIAN_CLASS:
                    counts["pedestrians"] += 1

                elif class_id in VEHICLE_CLASSES:

                    counts["vehicles"] += 1

                    if class_id == 2:
                        counts["cars"] += 1

                    elif class_id == 3:
                        counts["motorcycles"] += 1

                    elif class_id == 5:
                        counts["buses"] += 1

                    elif class_id == 7:
                        counts["trucks"] += 1

                detections.append({
                    "object": class_name,
                    "confidence": round(confidence, 3)
                })

        return annotated_frame, counts, detections

    def process_tracking_frame(self, frame):
        """
        YOLO detection combined with ByteTrack tracking.
        persist=True maintains tracking between frames.
        """

        results = self.model.track(
            source=frame,
            conf=self.confidence,
            imgsz=IMAGE_SIZE,
            classes=list(TARGET_CLASSES.keys()),
            device=self.device,
            tracker="bytetrack.yaml",
            persist=True,
            verbose=False
        )

        result = results[0]

        annotated_frame = result.plot(
            labels=True,
            conf=True
        )

        counts = self.get_empty_counts()
        detections = []

        if result.boxes is None:
            return annotated_frame, counts, detections

        boxes = result.boxes

        for index in range(len(boxes)):

            box = boxes[index]

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            class_name = TARGET_CLASSES.get(
                class_id, "Unknown"
            )

            track_id = None

            if boxes.id is not None:
                track_id = int(boxes.id[index].item())

            counts["total"] += 1

            if class_id == PEDESTRIAN_CLASS:
                counts["pedestrians"] += 1

            elif class_id in VEHICLE_CLASSES:

                counts["vehicles"] += 1

                if class_id == 2:
                    counts["cars"] += 1

                elif class_id == 3:
                    counts["motorcycles"] += 1

                elif class_id == 5:
                    counts["buses"] += 1

                elif class_id == 7:
                    counts["trucks"] += 1

            detections.append({
                "object": class_name,
                "confidence": round(confidence, 3),
                "track_id": track_id
            })

        return annotated_frame, counts, detections
