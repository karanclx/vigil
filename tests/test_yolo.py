from app.vision.yolo_detector import YOLODetector

detector = YOLODetector()

result = detector.detect("data/images/test.jpg")

print("Result:")
print(result)