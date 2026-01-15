# main.py
import cv2
import config
from activity_classifier import ActivityClassifier
from logger import ActivityLogger
from timeline import ActivityTimeline
from yolo_pose_tracker import YOLOPoseTracker
from phone_detector import PhoneDetector  # YOLOv8 phone detection

# -------------------------
# HELPER: DRAW TIMELINE BAR
# -------------------------
def draw_timeline_bar(frame, timeline, x, y, width=120, height=8):
    colors = {
        "working": (0, 255, 0),
        "idle": (0, 255, 255),
        "collaborating": (255, 0, 0),
        "break": (160, 160, 160),
        "on phone": (0, 0, 255)
    }

    if not timeline:
        return

    step = max(1, width // len(timeline))
    for i, act in enumerate(timeline):
        c = colors.get(act, (255, 255, 255))
        cv2.rectangle(
            frame,
            (x + i * step, y),
            (x + (i + 1) * step, y + height),
            c,
            -1
        )

    cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 255, 255), 1)


# -------------------------
# INITIALIZATION
# -------------------------
cap = cv2.VideoCapture(config.VIDEO_SOURCE)

# Optional: reduce buffer for smoother streaming
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

if not cap.isOpened():
    print("Error: Cannot connect to the RTSP stream")
    exit()

pose_tracker = YOLOPoseTracker()
phone_detector = PhoneDetector(model_path="yolov8n.pt", conf=0.5)

classifier = ActivityClassifier(
    movement_threshold=config.MOVEMENT_THRESHOLD,
    collaboration_distance=config.COLLABORATION_DISTANCE,
    idle_time=config.IDLE_TIME_THRESHOLD,
    break_time=config.BREAK_TIME_THRESHOLD
)

logger = ActivityLogger()
timeline = ActivityTimeline(max_length=50)

frame_count = 0


# -------------------------
# MAIN LOOP
# -------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to get frame. Reconnecting...")
            cap.release()
            cap = cv2.VideoCapture(config.VIDEO_SOURCE)
            continue

        frame_count += 1
        if frame_count % config.FRAME_SKIP != 0:
            continue

        # -------------------------
        # YOLOv8 POSE + TRACKING
        # -------------------------
        persons = pose_tracker.process(frame)

        # Build center positions for collaboration logic
        positions = {}
        for p in persons:
            x1, y1, x2, y2 = p["bbox"]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            positions[p["id"]] = (cx, cy)

        # -------------------------
        # DETECT PHONES IN FRAME
        # -------------------------
        phone_boxes = phone_detector.detect(frame)
        # Convert to center points for simpler comparison
        phone_centers = [
            ((int((x1 + x2) / 2), int((y1 + y2) / 2)), (x1, y1, x2, y2))
            for (x1, y1, x2, y2) in phone_boxes
        ]

        for person in persons:
            pid = person["id"]
            x1, y1, x2, y2 = person["bbox"]
            landmarks = person["keypoints"]
            name = f"Employee-{pid}"

            # Clamp bbox
            h, w, _ = frame.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # -------------------------
            # PHONE USAGE CHECK
            # -------------------------
            phone = False
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            for center, bbox in phone_centers:
                px, py = center
                # If phone is near person center (simple heuristic)
                if abs(px - cx) < (x2 - x1) // 2 and abs(py - cy) < (y2 - y1) // 2:
                    phone = True
                    # Draw phone box
                    cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 2)
                    cv2.putText(frame, "Phone", (bbox[0], bbox[1]-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                    break

            # -------------------------
            # ACTIVITY + PRODUCTIVITY
            # -------------------------
            activity = classifier.classify(pid, landmarks, positions)
            if phone:
                activity = "on phone"

            break_state = classifier.check_break(pid)
            if break_state:
                activity = break_state

            score = classifier.update_productivity(pid, activity)

            logger.log(name, activity)
            timeline.update(pid, activity)

            # -------------------------
            # DRAW UI
            # -------------------------
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.putText(
                frame,
                f"{name} | {activity} | Score: {score}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            draw_timeline_bar(frame, timeline.get(pid), x1, y2 + 5)

        cv2.imshow("Employee Activity Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


# -------------------------
# CLEANUP
# -------------------------
finally:
    cap.release()
    cv2.destroyAllWindows()
    logger.summary_csv("daily_activity_report.csv")
    print("Daily report saved: daily_activity_report.csv")
