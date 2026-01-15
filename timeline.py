from collections import deque

class ActivityTimeline:
    def __init__(self, max_length=40):
        self.data = {}
        self.max_length = max_length

    def update(self, pid, activity):
        if pid not in self.data:
            self.data[pid] = deque(maxlen=self.max_length)
        self.data[pid].append(activity)

    def get(self, pid):
        return self.data.get(pid, [])
