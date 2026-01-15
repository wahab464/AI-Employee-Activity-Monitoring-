# pose.py
import mediapipe as mp
import cv2
#from mediapipe.framework.formats import landmark_pb2

class PoseEstimator:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def get_landmarks(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.pose.process(image_rgb)

        if result.pose_landmarks:
            return result.pose_landmarks.landmark
        return None

    def draw_pose(self, image, landmarks):
        if landmarks is None:
            return

        self.mp_draw.draw_landmarks(
            image,
           # landmark_pb2.NormalizedLandmarkList(landmark=landmarks),
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
            connection_drawing_spec=self.mp_draw.DrawingSpec(color=(0,0,255), thickness=2)
        )
