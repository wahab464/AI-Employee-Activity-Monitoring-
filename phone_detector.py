from ultralytics import YOLO

class PhoneDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.5):
        self.model = YOLO(model_path)
        self.conf = conf
        self.phone_class_ids = [67]  # COCO class 67 = cell phone

    def detect(self, frame):
        results = self.model(frame)[0]
        phones = []
        for r in results.boxes.data.cpu().numpy():
            x1, y1, x2, y2, score, cls = r
            if int(cls) in self.phone_class_ids and score > self.conf:
                phones.append({"bbox": [int(x1), int(y1), int(x2), int(y2)], "score": float(score)})
        return phones
