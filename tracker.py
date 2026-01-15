# tracker.py
import math
import cv2
import numpy as np

class PersistentTracker:
    def __init__(self, dist_thresh=50, hist_thresh=0.3):
        self.next_id = 0
        self.tracks = {}  # id: centroid
        self.memory = {}  # id: histogram
        self.dist_thresh = dist_thresh
        self.hist_thresh = hist_thresh

    def compute_histogram(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0,1,2], None, [8,8,8], [0,180,0,256,0,256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def compare_hist(self, hist1, hist2):
        if hist1 is None or hist2 is None:
            return 1.0
        return cv2.compareHist(hist1.astype('float32'), hist2.astype('float32'), cv2.HISTCMP_BHATTACHARYYA)

    def update(self, frame, detections):
        updated_tracks = {}
        used_ids = set()

        for det in detections:
            x1, y1, x2, y2 = det
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            hist = self.compute_histogram(frame, det)

            best_match_id = None
            min_score = 1.0

            # Check memory for re-identification
            for tid, t_hist in self.memory.items():
                if tid in used_ids:
                    continue
                score = self.compare_hist(hist, t_hist)
                if score < self.hist_thresh and score < min_score:
                    best_match_id = tid
                    min_score = score

            # If no good match, check proximity to active tracks
            if best_match_id is None:
                for tid, (px, py) in self.tracks.items():
                    if tid in used_ids:
                        continue
                    dist = math.hypot(cx - px, cy - py)
                    if dist < self.dist_thresh:
                        best_match_id = tid
                        break

            # Assign new ID if still None
            if best_match_id is None:
                best_match_id = self.next_id
                self.next_id += 1

            updated_tracks[best_match_id] = (cx, cy)
            self.memory[best_match_id] = hist
            used_ids.add(best_match_id)

        self.tracks = updated_tracks
        return self.tracks
