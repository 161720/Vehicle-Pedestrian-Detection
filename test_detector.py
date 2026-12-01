
import cv2
from detector import TrafficDetector

detector = TrafficDetector()

image = cv2.imread("bus.jpg")

if image is None:
    raise FileNotFoundError("bus.jpg not found")

annotated, counts, detections = detector.process_frame(image)

print("\nDETECTION RESULTS")
print("-----------------")
print("Pedestrians:", counts["pedestrians"])
print("Vehicles:", counts["vehicles"])
print("Total objects:", counts["total"])
print("Details:", detections)

cv2.imwrite("output/test_detection.jpg", annotated)

print("\nSaved: output/test_detection.jpg")
