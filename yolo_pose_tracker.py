from ultralytics import YOLO

class YOLOPoseTracker:
    def __init__(self, model_path="yolov8n-pose.pt"):
        self.model = YOLO(model_path)

    def process(self, frame):
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            iou=0.5
        )

        persons = []

        for r in results:
            if r.boxes.id is None:
                continue

            for i, pid in enumerate(r.boxes.id.tolist()):
                x1, y1, x2, y2 = map(int, r.boxes.xyxy[i])
                keypoints = r.keypoints.xy[i]

                persons.append({
                    "id": int(pid),
                    "bbox": (x1, y1, x2, y2),
                    "keypoints": keypoints
                })

        return persons
