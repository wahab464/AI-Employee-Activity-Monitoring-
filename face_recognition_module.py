import cv2
import numpy as np
import os
import mediapipe as mp
from sklearn.metrics.pairwise import cosine_similarity

class FaceRecognizer:
    def __init__(self, face_dir="employees", threshold=0.6):
        self.threshold = threshold
        self.embeddings = []
        self.names = []

        self.mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )

        self.load_faces(face_dir)

    def extract_embedding(self, face):
        face = cv2.resize(face, (112, 112))
        face = face.astype("float32") / 255.0
        return face.flatten()  # simple embedding (can upgrade later)

    def load_faces(self, base_dir):
        for name in os.listdir(base_dir):
            person_path = os.path.join(base_dir, name)
            if not os.path.isdir(person_path):
                continue

            for img in os.listdir(person_path):
                img_path = os.path.join(person_path, img)
                image = cv2.imread(img_path)
                if image is None:
                    continue

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = self.mp_face.process(rgb)

                if not results.detections:
                    continue

                box = results.detections[0].location_data.relative_bounding_box
                h, w, _ = image.shape

                x1 = int(box.xmin * w)
                y1 = int(box.ymin * h)
                x2 = int((box.xmin + box.width) * w)
                y2 = int((box.ymin + box.height) * h)

                face = image[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                emb = self.extract_embedding(face)
                self.embeddings.append(emb)
                self.names.append(name)

        print(f"[INFO] Loaded {len(self.names)} known faces")

    def recognize(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.mp_face.process(rgb)

        if not results.detections:
            return None

        det = results.detections[0]
        box = det.location_data.relative_bounding_box
        h, w, _ = frame.shape

        x1 = int(box.xmin * w)
        y1 = int(box.ymin * h)
        x2 = int((box.xmin + box.width) * w)
        y2 = int((box.ymin + box.height) * h)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            return None

        emb = self.extract_embedding(face)
        sims = cosine_similarity([emb], self.embeddings)[0]

        best_idx = np.argmax(sims)
        if sims[best_idx] > self.threshold:
            return self.names[best_idx]

        return "Unknown"
