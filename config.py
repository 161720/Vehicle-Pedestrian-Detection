
MODEL_PATH = "yolo11s.pt"

# COCO class IDs
TARGET_CLASSES = {
    0: "Pedestrian",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

VEHICLE_CLASSES = [2, 3, 5, 7]
PEDESTRIAN_CLASS = 0

DEFAULT_CONFIDENCE = 0.20
IMAGE_SIZE = 1000

# Use GPU 0
DEVICE = 0
