# logger.py
import time
import csv
from collections import defaultdict

class ActivityLogger:
    def __init__(self):
        # Store activity logs per person: list of (activity, start_time, end_time)
        self.logs = defaultdict(list)
        # Temporary tracking of current activity per person
        self.current_activity = {}

    def log(self, person_id, activity):
        now = time.time()

        if person_id not in self.current_activity:
            # First log
            self.current_activity[person_id] = (activity, now)
            return

        last_activity, start_time = self.current_activity[person_id]

        if last_activity != activity:
            # Activity changed, save previous
            self.logs[person_id].append((last_activity, start_time, now))
            # Update current
            self.current_activity[person_id] = (activity, now)

    def finalize(self):
        """Call at end of session to close open activities"""
        now = time.time()
        for person_id, (activity, start_time) in self.current_activity.items():
            self.logs[person_id].append((activity, start_time, now))

    def summary_csv(self, filename="activity_summary.csv"):
        """Generate CSV summary"""
        self.finalize()

        with open(filename, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Employee ID", "Working (s)", "Idle (s)", "Collaborating (s)", "Break (s)"])
            for person_id, activities in self.logs.items():
                total = {"working":0, "idle":0, "collaborating":0, "break":0}
                for act, start, end in activities:
                    total[act] = total.get(act,0) + (end - start)
                writer.writerow([
                    person_id,
                    round(total.get("working",0)),
                    round(total.get("idle",0)),
                    round(total.get("collaborating",0)),
                    round(total.get("break",0))
                ])
        print(f"CSV summary saved to {filename}")
