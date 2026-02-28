from ultralytics import YOLO

class YOLODetector:
    def __init__(self):
    # loading a small pretrained model
      self.model = YOLO("yolov8n.pt")

    def detect(self, image_path):
      results = self.model(image_path)

      counts = {}
      threshold = 0.4  # ignore weak detections

      for r in results:
          for box in r.boxes:
              confidence = float(box.conf[0])

              if confidence < threshold:
                  continue

              class_id = int(box.cls[0])
              label = self.model.names[class_id]

              if label in counts:
                  counts[label] += 1
              else:
                  counts[label] = 1
  
      return {
        "objects": list(counts.keys()),
        "counts": counts
    }