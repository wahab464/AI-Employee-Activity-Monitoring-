# activity_classifier.py
import time
import math

# YOLOv8 Pose Keypoint Indices
NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


class ActivityClassifier:
    def __init__(
        self,
        movement_threshold=6.0,      # pixels
        collaboration_distance=150,
        idle_time=10,
        break_time=60
    ):
        self.wrist_motion_threshold = movement_threshold
        self.collaboration_distance = collaboration_distance
        self.break_time_threshold = break_time

        self.last_seen = {}
        self.last_activity = {}
        self.previous_pose = {}
        self.productivity = {}

    # -------------------------
    # POSE FEATURE EXTRACTION
    # -------------------------
    def extract_pose_features(self, landmarks):
        if landmarks is None or len(landmarks) < 17:
            return None

        try:
            return {
                "nose": landmarks[NOSE],
                "left_wrist": landmarks[LEFT_WRIST],
                "right_wrist": landmarks[RIGHT_WRIST],
                "left_shoulder": landmarks[LEFT_SHOULDER],
                "right_shoulder": landmarks[RIGHT_SHOULDER],
                "left_hip": landmarks[LEFT_HIP],
                "right_hip": landmarks[RIGHT_HIP],
                "left_knee": landmarks[LEFT_KNEE],
                "right_knee": landmarks[RIGHT_KNEE],
                "left_ankle": landmarks[LEFT_ANKLE],
                "right_ankle": landmarks[RIGHT_ANKLE],
            }
        except Exception:
            return None

    # -------------------------
    # WRIST MOTION (PIXEL SPACE)
    # -------------------------
    def wrist_motion(self, person_id, features):
        prev = self.previous_pose.get(person_id)
        self.previous_pose[person_id] = features

        if prev is None:
            return 0.0

        def dist(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        dl = dist(features["left_wrist"], prev["left_wrist"])
        dr = dist(features["right_wrist"], prev["right_wrist"])

        return (dl + dr) / 2

    # -------------------------
    # PHONE USAGE DETECTION
    # -------------------------
    def detect_phone_usage(self, features, motion):
        """
        Phone usage = wrist close to face + low movement
        """
        nose = features["nose"]
        lw = features["left_wrist"]
        rw = features["right_wrist"]

        def near(a, b, t=40):  # pixels
            return abs(a[0] - b[0]) < t and abs(a[1] - b[1]) < t

        wrist_near_face = near(lw, nose) or near(rw, nose)

        return wrist_near_face and motion < self.wrist_motion_threshold * 0.7

    # -------------------------
    # SITTING vs STANDING DETECTION
    # -------------------------
    def posture(self, features):
        try:
            # Use knee angles
            def angle(a, b, c):
                ab = (b[0] - a[0], b[1] - a[1])
                cb = (b[0] - c[0], b[1] - c[1])
                dot = ab[0]*cb[0] + ab[1]*cb[1]
                mag_ab = math.hypot(*ab)
                mag_cb = math.hypot(*cb)
                if mag_ab*mag_cb == 0:
                    return 0
                cos_angle = max(-1, min(1, dot / (mag_ab*mag_cb)))
                return math.degrees(math.acos(cos_angle))

            left_angle = angle(
                features["left_hip"], features["left_knee"], features["left_ankle"]
            )
            right_angle = angle(
                features["right_hip"], features["right_knee"], features["right_ankle"]
            )

            avg_angle = (left_angle + right_angle) / 2

            if avg_angle > 160:
                return "standing"
            elif avg_angle < 120:
                return "sitting"
            else:
                return "unknown"
        except Exception:
            return "unknown"

    # -------------------------
    # ACTIVITY CLASSIFICATION
    # -------------------------
    def classify(self, person_id, landmarks, all_positions):
        now = time.time()
        self.last_seen[person_id] = now

        features = self.extract_pose_features(landmarks)
        if features is None:
            return "idle"

        motion = self.wrist_motion(person_id, features)
        phone = self.detect_phone_usage(features, motion)

        # ---- Collaboration
        cx, cy = all_positions.get(person_id, (0, 0))
        nearby = 0
        for oid, (ox, oy) in all_positions.items():
            if oid != person_id:
                if math.hypot(cx - ox, cy - oy) <= self.collaboration_distance:
                    nearby += 1

        # ---- Final activity
        if phone:
            activity = "on phone"
        elif nearby >= 1 and motion > self.wrist_motion_threshold:
            activity = "collaborating"
        elif motion > self.wrist_motion_threshold:
            activity = "working"
        else:
            activity = "idle"

        self.last_activity[person_id] = activity
        self.update_productivity(person_id, activity)

        return activity

    # -------------------------
    # PRODUCTIVITY SCORE (0–100)
    # -------------------------
    def update_productivity(self, person_id, activity):
        delta = {
            "working": 1.5,
            "collaborating": 1.0,
            "idle": -0.5,
            "on phone": -2.0,
            "break": 0
        }

        self.productivity.setdefault(person_id, 50)
        self.productivity[person_id] += delta.get(activity, 0)
        self.productivity[person_id] = max(0, min(100, self.productivity[person_id]))

        return int(self.productivity[person_id])

    # -------------------------
    # BREAK CHECK
    # -------------------------
    def check_break(self, person_id):
        last = self.last_seen.get(person_id)
        if last is None:
            return "break"
        if time.time() - last > self.break_time_threshold:
            return "break"
        return None
